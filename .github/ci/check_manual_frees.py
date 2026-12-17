#!/usr/bin/env python3
"""Ratchet on explicit ggml releases outside destructors.

Rule (CLAUDE.md, "C++ style for new and refactored code"): the release calls in
RELEASE_CALLS appear only in destructors of our RAII classes; everywhere else
ggml resources are held in ggml-cpp.h smart pointers owned by our classes.

For every C/C++/CUDA/HIP file under SCOPES this counts the release calls that
are not inside a destructor body, and compares the counts with BASELINE_PATH:

1. A file whose count rises above its baseline fails; a file the baseline does
   not list has a baseline of 0, so a new file fails with any call.
2. A file whose count drops below its baseline fails until the baseline is
   lowered in the same change, so the baseline always matches the tree.
3. With --base, a baseline entry higher than the one at the base commit fails:
   the ratchet only moves down. A base without a baseline file sets no limit.

How a call is found: comments and string/character literals are blanked, then
`name(` is matched as a whole word. A destructor body is the brace block after
`~Name()` (optionally `Class::~Name()`, `(void)`, `noexcept`, `override`,
`final`); calls anywhere in it, lambdas included, are not counted.

Limits:
- A call in a helper that only a destructor calls still counts.
- A release that is not written as `name(`, e.g. a function pointer such as
  `&ggml_free` or a macro that expands to a call, is not counted.
- Declarations of these names would count as calls; no scanned file has one.
- Raw string literals are not recognised; no scanned file has one.
- A renamed or moved file is a new file: carry its baseline entry over.

Usage: check_manual_frees.py [--base REF]      (check)
       check_manual_frees.py --write-baseline  (rewrite the baseline from the tree)
"""

from __future__ import annotations

import argparse
import json
import os
import re
import subprocess
import sys
from pathlib import Path

RELEASE_CALLS = (
    "ggml_free",
    "ggml_gallocr_free",
    "ggml_backend_buffer_free",
    "ggml_backend_sched_free",
    "ggml_backend_free",
    "ggml_backend_event_free",
    "retire_cuda_graph_arena",
)
SCOPES = (
    "server/src/inkling2/",
    "server/src/common/graph/",
)
SOURCE_SUFFIXES = (".c", ".cc", ".cpp", ".cxx", ".cu", ".cuh", ".h", ".hh", ".hpp", ".hxx")
BASELINE_PATH = ".github/ci/manual_frees_baseline.json"

CALL = re.compile(r"\b(?:" + "|".join(RELEASE_CALLS) + r")\s*\(")
DESTRUCTOR_HEAD = re.compile(
    r"~\s*[A-Za-z_]\w*\s*\(\s*(?:void\s*)?\)\s*"
    r"(?:(?:noexcept(?:\s*\([^()]*\))?|override|final)\s*)*\{"
)


def blank_comments_and_literals(source: str) -> str:
    """Replace comments and string/char literals with spaces, keeping newlines and offsets."""
    out: list[str] = []
    i, n = 0, len(source)
    while i < n:
        if source.startswith("//", i):
            j = source.find("\n", i)
            j = n if j < 0 else j
        elif source.startswith("/*", i):
            j = source.find("*/", i + 2)
            j = n if j < 0 else j + 2
        elif source[i] == '"' or (source[i] == "'" and not (i > 0 and source[i - 1].isalnum())):
            # A quote after an alphanumeric is a digit separator (1'000), not a literal.
            j = i + 1
            while j < n and source[j] != source[i] and source[j] != "\n":
                j += 2 if source[j] == "\\" else 1
            j = min(j + 1, n)
        else:
            out.append(source[i])
            i += 1
            continue
        out.append(re.sub(r"[^\n]", " ", source[i:j]))
        i = j
    return "".join(out)


def destructor_bodies(code: str) -> list[tuple[int, int]]:
    """[start, end) offsets of every destructor body in comment-free code."""
    bodies: list[tuple[int, int]] = []
    for m in DESTRUCTOR_HEAD.finditer(code):
        open_brace = m.end() - 1
        depth = 0
        for j in range(open_brace, len(code)):
            if code[j] == "{":
                depth += 1
            elif code[j] == "}":
                depth -= 1
                if depth == 0:
                    bodies.append((open_brace, j + 1))
                    break
    return bodies


def count_releases(source: str) -> int:
    """Number of release calls outside destructor bodies."""
    code = blank_comments_and_literals(source)
    bodies = destructor_bodies(code)
    return sum(1 for m in CALL.finditer(code) if not any(b <= m.start() < e for b, e in bodies))


def scan(root: Path) -> dict[str, int]:
    """{repo-relative path: count} for every scanned file with a nonzero count."""
    counts: dict[str, int] = {}
    for scope in SCOPES:
        for path in sorted((root / scope).rglob("*")):
            if path.is_file() and path.suffix in SOURCE_SUFFIXES:
                n = count_releases(path.read_text(encoding="utf-8", errors="replace"))
                if n:
                    counts[path.relative_to(root).as_posix()] = n
    return counts


def compare(
    counts: dict[str, int],
    baseline: dict[str, int],
    base_baseline: dict[str, int] | None = None,
) -> list[str]:
    """Return one message per violation; empty when the tree meets the ratchet."""
    errors: list[str] = []
    for path in sorted(set(counts) | set(baseline)):
        have, allowed = counts.get(path, 0), baseline.get(path, 0)
        if have > allowed:
            what = "a new file" if path not in baseline else f"baseline {allowed}"
            errors.append(f"{path}: {have} explicit release call(s) outside destructors ({what})")
        elif have < allowed:
            errors.append(
                f"{path}: {have} explicit release call(s), baseline {allowed}: "
                f"lower the baseline to {have} in {BASELINE_PATH}"
            )
    if base_baseline is not None:
        for path in sorted(baseline):
            before = base_baseline.get(path, 0)
            if baseline[path] > before:
                errors.append(
                    f"{path}: baseline raised from {before} to {baseline[path]}; it may only go down"
                )
    return errors


def read_baseline_at(ref: str, root: Path) -> dict[str, int] | None:
    """The baseline at a commit; None if it did not exist there (the ratchet starts here)."""
    resolved = subprocess.run(
        ["git", "rev-parse", "--verify", "--quiet", f"{ref}^{{commit}}"],
        cwd=root,
        capture_output=True,
    )
    if resolved.returncode != 0:
        raise SystemExit(f"check_manual_frees: --base {ref} is not a commit in {root}")
    proc = subprocess.run(
        ["git", "show", f"{ref}:{BASELINE_PATH}"], cwd=root, capture_output=True, text=True
    )
    return json.loads(proc.stdout) if proc.returncode == 0 else None


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n", 1)[0])
    parser.add_argument("--base", help="commit whose baseline this one may not exceed")
    parser.add_argument("--root", default=".", help="repository root (default: .)")
    parser.add_argument(
        "--write-baseline", action="store_true", help="rewrite the baseline from the tree"
    )
    args = parser.parse_args(argv)

    root = Path(args.root)
    counts = scan(root)
    baseline_file = root / BASELINE_PATH
    if args.write_baseline:
        baseline_file.parent.mkdir(parents=True, exist_ok=True)
        baseline_file.write_text(
            json.dumps(counts, indent=2, sort_keys=True) + "\n", encoding="utf-8"
        )
        print(f"wrote {BASELINE_PATH}: {sum(counts.values())} call(s) in {len(counts)} file(s)")
        return 0

    baseline = json.loads(baseline_file.read_text(encoding="utf-8"))
    errors = compare(counts, baseline, read_baseline_at(args.base, root) if args.base else None)
    for e in errors:
        print(f"::error::{e}" if "GITHUB_ACTIONS" in os.environ else e)
    if not errors:
        print(
            f"explicit releases outside destructors: {sum(counts.values())} in {len(counts)} file(s), at baseline"
        )
    return 1 if errors else 0


if __name__ == "__main__":
    sys.exit(main())
