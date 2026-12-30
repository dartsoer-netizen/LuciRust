#!/usr/bin/env python3
"""Check that newly added LUCE_* / GGML_* env flags are documented and expire.

Diff-scoped ratchet: only inspects flags and ENVIRONMENT.md entries newly added
in the PR diff (`base..head`), so pre-existing flags and wording edits to
existing rows never fail unrelated PRs.

Rules:
1. Any new `LUCE_*` or `GGML_*` environment variable read in production C/C++/
   CUDA/HIP source (`server/src/` or `server/deps/llama.cpp/ggml/src/`) must be
   documented in `server/docs/ENVIRONMENT.md` (table row or inventory bullet;
   exact name or wildcard prefix).
2. Any newly added `KILL SWITCH` or `BURN-IN` entry (or new alias on one) in
   `server/docs/ENVIRONMENT.md` must include a valid calendar date
   `remove-by: YYYY-MM-DD`.

With --scope new, rule 1 is for every environment variable that new/luci or
new/app/src reads, C++ or Rust, whatever its name, and the document of both
rules is new/docs/environment.md. A missing document documents nothing.
`env!` is not a read: it takes a value of the build.

Usage: check_env_flags.py --base origin/main --head HEAD [--scope server|new]
"""

from __future__ import annotations

import argparse
import datetime
import os
import re
import subprocess
import sys
from collections.abc import Callable
from dataclasses import dataclass
from fnmatch import fnmatchcase

SOURCE_PREFIXES = (
    "server/src/",
    "server/deps/llama.cpp/ggml/src/",
)
ENV_DOC_PATH = "server/docs/ENVIRONMENT.md"

# Strip C/C++ block and line comments before scanning for env reads.
BLOCK_COMMENT = re.compile(r"/\*.*?\*/", re.DOTALL)
LINE_COMMENT = re.compile(r"//[^\n]*")

# Matches getenv(...) and env_* helpers across arbitrary line breaks.
ENV_READ_CALL = re.compile(
    r"""(?:\bgetenv|\b[a-z0-9_]*env_[a-z0-9_]+)\s*\(\s*"((?:LUCE|GGML)_[A-Z0-9_]+)" """.rstrip(),
    re.DOTALL,
)

# Markdown table row or generated inventory bullet in server/docs/ENVIRONMENT.md:
# | `FLAG_A` / `FLAG_B` | default | purpose |
# - `FLAG_A` - location (optional description)
DOC_ROW = re.compile(r"^\|\s*([^|]+?)\s*\|\s*([^|]*?)\s*\|\s*(.+?)\s*\|\s*$")
INVENTORY_BULLET = re.compile(r"^-\s+`((?:LUCE|GGML)_[A-Z0-9_*]+)`(.*)$")
BACKTICK_FLAG = re.compile(r"`((?:LUCE|GGML)_[A-Z0-9_*]+)`")
EXPIRY_KIND = re.compile(r"\b(?:KILL\s+SWITCH|BURN-IN)\b", re.IGNORECASE)
REMOVE_BY = re.compile(r"\bremove-by:\s*(\d{4}-\d{2}-\d{2})\b", re.IGNORECASE)


def git(*args: str) -> str:
    return subprocess.run(["git", *args], check=True, capture_output=True, text=True).stdout


def strip_comments(source: str) -> str:
    """Remove C/C++ comments so commented-out getenv calls are never matched."""
    without_blocks = BLOCK_COMMENT.sub(" ", source)
    return LINE_COMMENT.sub("", without_blocks)


def extract_flags_from_source(source: str) -> set[str]:
    """Extract LUCE_* / GGML_* flag names read via getenv or *env_* helpers."""
    cleaned = strip_comments(source)
    return {m.group(1) for m in ENV_READ_CALL.finditer(cleaned)}


# new/: every read of the environment counts, whatever the name. A read is named
# by its literal, else by the text of its argument, else by the function.
NEW_CPP_READ = re.compile(
    r'\b(?:secure_)?getenv\s*\(\s*(?:"(?P<name>[^"]*)"|(?P<argument>[^)]*))', re.DOTALL
)
NEW_HELPER_READ = re.compile(r'\b[a-z0-9_]*env_[a-z0-9_]+\s*\(\s*"(?P<name>[A-Z][A-Z0-9_]*)"')
# Rust: env::var, var_os, vars and vars_os, called or imported.
NEW_RUST_READ = re.compile(
    r"\benv\s*::\s*(?:\{[^}]*?\b(?P<imported>vars?(?:_os)?)\b[^}]*\}"
    r'|(?P<function>vars?(?:_os)?)\b(?:\s*\(\s*(?:"(?P<name>[^"]*)"|(?P<argument>[^)]*)))?)'
)


def extract_new_flags(source: str) -> set[str]:
    """Names of the environment variables that a source of new/ reads."""
    cleaned = strip_comments(source)
    names = {m["name"] for m in NEW_HELPER_READ.finditer(cleaned)}
    for m in NEW_CPP_READ.finditer(cleaned):
        names.add(m["name"] or m["argument"].strip() or "getenv")
    for m in NEW_RUST_READ.finditer(cleaned):
        function = m["function"] or m["imported"]
        names.add(m["name"] or (m["argument"] or "").strip() or f"env::{function}")
    return names


@dataclass(frozen=True)
class Scope:
    """What differs between the trees that the check reads."""

    prefixes: tuple[str, ...]
    doc: str
    reads: Callable[[str], set[str]]  # the variables that a source reads
    bullet: re.Pattern[str]  # an inventory bullet of the document
    backtick: re.Pattern[str]  # a variable name in a table cell
    grep: str  # finds the files of a commit that may read a variable


SERVER = Scope(
    SOURCE_PREFIXES,
    ENV_DOC_PATH,
    extract_flags_from_source,
    INVENTORY_BULLET,
    BACKTICK_FLAG,
    r'"(LUCE|GGML)_[A-Z0-9_]+"',
)
NEW = Scope(
    ("new/luci/", "new/app/src/"),
    "new/docs/environment.md",
    extract_new_flags,
    re.compile(r"^-\s+`([A-Za-z_][A-Za-z0-9_*]*)`(.*)$"),
    re.compile(r"`([A-Za-z_][A-Za-z0-9_*]*)`"),
    r"getenv|env_|env *::",
)
SCOPE_TABLE = {"server": SERVER, "new": NEW}


def parse_doc(doc_text: str, scope: Scope = SERVER) -> tuple[set[str], dict[str, str]]:
    """Return (documented flag patterns, {flag_pattern: purpose}) from the scope's document."""
    documented: set[str] = set()
    purposes: dict[str, str] = {}
    for line in doc_text.splitlines():
        m = DOC_ROW.match(line)
        if m:
            col_var, _col_def, col_purpose = m.group(1), m.group(2), m.group(3)
            for flag in scope.backtick.findall(col_var):
                documented.add(flag)
                purposes[flag] = col_purpose
            continue
        b = scope.bullet.match(line)
        if b:
            flag, desc = b.group(1), b.group(2)
            documented.add(flag)
            purposes.setdefault(flag, desc)
    return documented, purposes


def is_documented(flag: str, documented: set[str]) -> bool:
    if flag in documented:
        return True
    return any("*" in pat and fnmatchcase(flag, pat) for pat in documented)


def has_valid_remove_by(text: str) -> bool:
    for m in REMOVE_BY.finditer(text):
        try:
            datetime.date.fromisoformat(m.group(1))
            return True
        except ValueError:
            continue
    return False


def check_changes(
    changed_sources: dict[str, str],
    base_source_flags: set[str],
    base_doc_text: str,
    head_doc_text: str,
    scope: Scope = SERVER,
) -> list[tuple[str, str, str]]:
    """Return list of (location, flag, problem) violations."""
    violations: list[tuple[str, str, str]] = []
    head_documented, head_purposes = parse_doc(head_doc_text, scope)
    _base_documented, base_purposes = parse_doc(base_doc_text, scope)

    # 1. Every genuinely new flag in production source must be documented.
    seen_undoc: set[tuple[str, str]] = set()
    for path, content in sorted(changed_sources.items()):
        if not any(path.startswith(prefix) for prefix in scope.prefixes):
            continue
        for flag in sorted(scope.reads(content)):
            if flag in base_source_flags:
                continue
            if not is_documented(flag, head_documented) and (path, flag) not in seen_undoc:
                seen_undoc.add((path, flag))
                violations.append(
                    (
                        path,
                        flag,
                        f"new env flag `{flag}` is not documented in `{scope.doc}`",
                    )
                )

    # 2. Every newly added (or newly marked) KILL SWITCH / BURN-IN entry needs a valid remove-by date.
    for flag, purpose in sorted(head_purposes.items()):
        if not EXPIRY_KIND.search(purpose):
            continue
        if EXPIRY_KIND.search(base_purposes.get(flag, "")):
            continue
        if not has_valid_remove_by(purpose):
            violations.append(
                (
                    scope.doc,
                    flag,
                    f"new KILL SWITCH / BURN-IN entry `{flag}` must include a valid "
                    "`remove-by: YYYY-MM-DD` date",
                )
            )

    return violations


def read_git_file(rev: str, path: str) -> str:
    res = subprocess.run(["git", "show", f"{rev}:{path}"], capture_output=True, text=True)
    return res.stdout if res.returncode == 0 else ""


def collect_base_source_flags(base_rev: str, scope: Scope = SERVER) -> set[str]:
    """Scan all production source files at `base_rev` that scope.grep finds."""
    res = subprocess.run(
        [
            "git",
            "grep",
            "-l",
            "-E",
            scope.grep,
            base_rev,
            "--",
            *scope.prefixes,
        ],
        capture_output=True,
        text=True,
    )
    if res.returncode not in (0, 1):
        res.check_returncode()
    flags: set[str] = set()
    prefix = f"{base_rev}:"
    for entry in res.stdout.splitlines():
        path = entry[len(prefix) :] if entry.startswith(prefix) else entry
        flags.update(scope.reads(read_git_file(base_rev, path)))
    return flags


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n", 1)[0])
    parser.add_argument("--base", required=True)
    parser.add_argument("--head", required=True)
    parser.add_argument(
        "--scope", choices=SCOPE_TABLE, default="server", help="tree to check (default: server)"
    )
    args = parser.parse_args(argv)
    scope = SCOPE_TABLE[args.scope]

    base = git("merge-base", args.base, args.head).strip()
    changed_paths = [
        p
        for p in git(
            "diff",
            "--name-only",
            "--diff-filter=ACMR",
            f"{base}..{args.head}",
            "--",
            *scope.prefixes,
            scope.doc,
        ).splitlines()
        if p
    ]
    if not changed_paths:
        text = "## Env flag policy: no source or ENVIRONMENT.md changes"
        print(text)
        summary = os.environ.get("GITHUB_STEP_SUMMARY")
        if summary:
            with open(summary, "a") as fh:
                fh.write(text + "\n")
        return 0

    changed_sources = {
        p: read_git_file(args.head, p)
        for p in changed_paths
        if any(p.startswith(prefix) for prefix in scope.prefixes)
    }
    base_source_flags = collect_base_source_flags(base, scope) if changed_sources else set()
    base_doc_text = read_git_file(base, scope.doc)
    head_doc_text = read_git_file(args.head, scope.doc)

    violations = check_changes(
        changed_sources, base_source_flags, base_doc_text, head_doc_text, scope
    )
    report = ["| Location | Flag | Problem |", "|---|---|---|"]
    for loc, flag, problem in violations:
        print(f"::error file={loc},title=Env flag {flag}::{problem}")
        report.append(f"| `{loc}` | `{flag}` | {problem.replace('|', '/')} |")

    if violations:
        text = "\n".join(
            [
                f"## Env flag policy: {len(violations)} problem(s)",
                "",
                *report,
                "",
                f"Document new flags in `{scope.doc}` and add a valid `remove-by: YYYY-MM-DD` "
                "to any new KILL SWITCH or BURN-IN entry (prefer CLI flags or defaults).",
            ]
        )
    else:
        text = "## Env flag policy: OK"
    print(text)
    summary = os.environ.get("GITHUB_STEP_SUMMARY")
    if summary:
        with open(summary, "a") as fh:
            fh.write(text + "\n")
    return 1 if violations else 0


if __name__ == "__main__":
    sys.exit(main())
