#!/usr/bin/env python3
"""Ratchet on architecture names in code that must not know about models.

Rule: common/, pflash/ and placement/ name no architecture. builder/ is the
only place outside model directories that does.

For every C/C++/CUDA/HIP file under SCOPES this counts the identifiers and
string literals that contain an architecture name, and compares the counts
with BASELINE_PATH:

1. A file whose count rises above its baseline fails; a file the baseline does
   not list has a baseline of 0, so a new file fails with any name.
2. A file whose count drops below its baseline fails until the baseline is
   lowered in the same change, so the baseline always matches the tree.
3. With --base, a baseline entry higher than the one at the base commit fails,
   unless the total of its directory did not rise: moved code takes its entries
   along (ratchet.py). A base without a baseline file sets no limit.

What counts: comments and `#include` lines are dropped. Then every identifier
and every string literal that contains one of NAMES, case-insensitive, as a
substring counts once, however many names it contains. So `Qwen35Weights`,
`ds4_seq_len`, `"LUCE_DS4_PAGED"` and `"qwen3"` each count once.

Limits:
- A name split across tokens or built at run time is not counted.
- Raw string literals are not recognised.
- `moss` and `ds4` match inside longer words; no scanned identifier has one
  that is not about the model today.
- A renamed or moved file is a new file: move its baseline entry too.

With --scope new, the files are those of new/luci/graph and new/luci/testing,
with a baseline of their own (SCOPE_TABLE).

Usage: check_arch_names.py [--base REF]      (check)
       check_arch_names.py --write-baseline  (rewrite the baseline from the tree)
       check_arch_names.py --list            (each counted token per file)
       Each also takes --scope server|new (default: server).
"""

from __future__ import annotations

import argparse
import json
import os
import re
import subprocess
import sys
from dataclasses import dataclass
from pathlib import Path

from ratchet import raised

NAMES = (
    "qwen3",
    "qwen35",
    "qwen4exp",
    "bailing",
    "deepseek",
    "ds4",
    "gemma",
    "laguna",
    "inkling",
    "moss",
)
SCOPES = (
    "server/src/common/",
    "server/src/pflash/",
    "server/src/placement/",
)
SOURCE_SUFFIXES = (".c", ".cc", ".cpp", ".cxx", ".cu", ".cuh", ".h", ".hh", ".hpp", ".hxx", ".inc")
BASELINE_PATH = ".github/ci/arch_names_baseline.json"


@dataclass(frozen=True)
class Scope:
    """What differs between the trees that the check reads."""

    roots: tuple[str, ...]
    baseline: str


SERVER = Scope(SCOPES, BASELINE_PATH)
NEW = Scope(("new/luci/graph/", "new/luci/testing/"), ".github/ci/arch_names_baseline_new.json")
SCOPE_TABLE = {"server": SERVER, "new": NEW}

NAME = re.compile("|".join(NAMES), re.IGNORECASE)
# A string literal (with an optional encoding prefix), or an identifier.
TOKEN = re.compile(r'(?:\b(?:u8|u|U|L))?"(?:[^"\\\n]|\\.)*"|[A-Za-z_]\w*')
INCLUDE_LINE = re.compile(r"^[ \t]*#[ \t]*include\b[^\n]*", re.MULTILINE)


def strip_comments(source: str) -> str:
    """Remove // and /* */ comments, keeping string and character literals and newlines."""
    out: list[str] = []
    i, n = 0, len(source)
    while i < n:
        if source.startswith("//", i):
            j = source.find("\n", i)
            i = n if j < 0 else j
        elif source.startswith("/*", i):
            j = source.find("*/", i + 2)
            j = n if j < 0 else j + 2
            out.append("\n" * source.count("\n", i, j))
            i = j
        elif source[i] == '"' or (source[i] == "'" and not (i > 0 and source[i - 1].isalnum())):
            # A quote after an alphanumeric is a digit separator (1'000), not a literal.
            j = i + 1
            while j < n and source[j] != source[i] and source[j] != "\n":
                j += 2 if source[j] == "\\" else 1
            out.append(source[i : j + 1])
            i = j + 1
        else:
            out.append(source[i])
            i += 1
    return "".join(out)


def named_tokens(source: str) -> list[str]:
    """Identifiers and string literals that contain an architecture name."""
    code = INCLUDE_LINE.sub("", strip_comments(source))
    return [m.group(0) for m in TOKEN.finditer(code) if NAME.search(m.group(0))]


def scan(root: Path, scope: Scope = SERVER) -> dict[str, list[str]]:
    """{repo-relative path: counted tokens} for every scanned file with one."""
    found: dict[str, list[str]] = {}
    for directory in scope.roots:
        for path in sorted((root / directory).rglob("*")):
            if path.is_file() and path.suffix in SOURCE_SUFFIXES:
                tokens = named_tokens(path.read_text(encoding="utf-8", errors="replace"))
                if tokens:
                    found[path.relative_to(root).as_posix()] = tokens
    return found


def compare(
    counts: dict[str, int],
    baseline: dict[str, int],
    base_baseline: dict[str, int] | None = None,
    baseline_path: str = BASELINE_PATH,
) -> list[str]:
    """Return one message per violation; empty when the tree meets the ratchet."""
    errors: list[str] = []
    for path in sorted(set(counts) | set(baseline)):
        have, allowed = counts.get(path, 0), baseline.get(path, 0)
        if have > allowed:
            what = "a new file" if path not in baseline else f"baseline {allowed}"
            errors.append(f"{path}: {have} architecture name(s) ({what})")
        elif have < allowed:
            errors.append(
                f"{path}: {have} architecture name(s), baseline {allowed}: "
                f"lower the baseline to {have} in {baseline_path}"
            )
    if base_baseline is not None:
        errors += [f"{path}: {why}" for path, why in raised(baseline, base_baseline).items()]
    return errors


def read_baseline_at(
    ref: str, root: Path, baseline_path: str = BASELINE_PATH
) -> dict[str, int] | None:
    """The baseline at a commit; None if it did not exist there (the ratchet starts here)."""
    resolved = subprocess.run(
        ["git", "rev-parse", "--verify", "--quiet", f"{ref}^{{commit}}"],
        cwd=root,
        capture_output=True,
    )
    if resolved.returncode != 0:
        raise SystemExit(f"check_arch_names: --base {ref} is not a commit in {root}")
    proc = subprocess.run(
        ["git", "show", f"{ref}:{baseline_path}"], cwd=root, capture_output=True, text=True
    )
    return json.loads(proc.stdout) if proc.returncode == 0 else None


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n", 1)[0])
    parser.add_argument("--base", help="commit whose baseline this one may not exceed")
    parser.add_argument("--root", default=".", help="repository root (default: .)")
    parser.add_argument(
        "--write-baseline", action="store_true", help="rewrite the baseline from the tree"
    )
    parser.add_argument("--list", action="store_true", help="print the counted tokens per file")
    parser.add_argument(
        "--scope", choices=SCOPE_TABLE, default="server", help="tree to check (default: server)"
    )
    args = parser.parse_args(argv)

    root = Path(args.root)
    scope = SCOPE_TABLE[args.scope]
    found = scan(root, scope)
    counts = {path: len(tokens) for path, tokens in found.items()}
    if args.list:
        for path, tokens in found.items():
            print(f"{path}: {len(tokens)}: {' '.join(sorted(set(tokens)))}")
        print(f"{sum(counts.values())} name(s) in {len(counts)} file(s)")
        return 0
    baseline_file = root / scope.baseline
    if args.write_baseline:
        baseline_file.parent.mkdir(parents=True, exist_ok=True)
        baseline_file.write_text(
            json.dumps(counts, indent=2, sort_keys=True) + "\n", encoding="utf-8"
        )
        print(f"wrote {scope.baseline}: {sum(counts.values())} name(s) in {len(counts)} file(s)")
        return 0

    baseline = json.loads(baseline_file.read_text(encoding="utf-8"))
    base = read_baseline_at(args.base, root, scope.baseline) if args.base else None
    errors = compare(counts, baseline, base, scope.baseline)
    for e in errors:
        print(f"::error::{e}" if "GITHUB_ACTIONS" in os.environ else e)
    if not errors:
        print(f"architecture names: {sum(counts.values())} in {len(counts)} file(s), at baseline")
    return 1 if errors else 0


if __name__ == "__main__":
    sys.exit(main())
