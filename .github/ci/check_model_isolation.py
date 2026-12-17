#!/usr/bin/env python3
"""Ratchet on the model directories each file under server/src reaches by #include.

Rule (CLAUDE.md, "Rules for the refactor", Dependencies): entry points ->
builder/ -> models -> common/. Outside builder/, a file reaches no model
other than its own, whether it includes the model's header directly or
through other non-model files.

For every C/C++/CUDA/HIP file under server/src this counts the model
directories it reaches and compares the counts with BASELINE_PATH:

1. A file whose count rises above its baseline fails; a file the baseline does
   not list has a baseline of 0, so a new file fails with any reach.
2. A file whose count drops below its baseline fails until the baseline is
   lowered in the same change, so the baseline always matches the tree.
3. With --base, a baseline entry higher than the one at the base commit fails:
   the ratchet only moves down. A base without a baseline file sets no limit.

How a file reaches a model:
- Every `#include "..."` is resolved the way the compiler resolves it: first
  next to the including file, then through the include directories in
  LUCE_SRC_INCLUDE_DIRS (server/CMakeLists.txt), in their order; the first
  file found wins. Bare names (`#include "qwen35_backend.h"`) are resolved
  this way too. An include that resolves to no file under server/src (ggml,
  the standard library, a generated header) is not followed. Angle-bracket
  includes are not read.
- A file belongs to the model whose directory (MODEL_DIRS) it is in. The root
  `internal.h` belongs to qwen35: it holds Qwen35 internals.
- From a file, includes are followed through non-model files, transitively.
  An included model file adds its model and is not followed further: what
  that file reaches is counted for that file. builder/ files are not
  followed either: an entry point reaching models through builder/ is the
  allowed path.
- The count is the number of distinct models reached, not counting the
  file's own model. builder/ files are not counted.

Limits:
- Includes inside `#if` blocks are followed whatever the condition: this
  reads text, not a configured build. Commented-out includes are not.
- Only LUCE_SRC_INCLUDE_DIRS is read. A target with extra include
  directories (hip_compat for luce_common) can resolve a bare name
  differently; no scanned include depends on that today.
- A renamed or moved file is a new file: carry its baseline entry over.

Usage: check_model_isolation.py [--base REF]      (check)
       check_model_isolation.py --write-baseline  (rewrite the baseline from the tree)
       check_model_isolation.py --list            (each file and the models it reaches)
"""

from __future__ import annotations

import argparse
import json
import os
import re
import subprocess
import sys
from pathlib import Path

SRC = "server/src"
CMAKE_FILE = "server/CMakeLists.txt"
MODEL_DIRS = frozenset(
    {
        "bailingmoe3",
        "deepseek4",
        "gemma4",
        "inkling2",
        "laguna",
        "moss_image",
        "qwen3",
        "qwen35",
        "qwen35moe",
        "qwen4exp",
    }
)
# Files outside a model directory that belong to a model.
MODEL_FILES = {"internal.h": "qwen35"}
BUILDER = "builder"
SOURCE_SUFFIXES = (".c", ".cc", ".cpp", ".cxx", ".cu", ".cuh", ".h", ".hh", ".hpp", ".hxx", ".inc")
BASELINE_PATH = ".github/ci/model_isolation_baseline.json"

INCLUDE = re.compile(r'^[ \t]*#[ \t]*include[ \t]*"([^"]+)"', re.MULTILINE)
SRC_INCLUDE_DIRS = re.compile(r"set\(\s*LUCE_SRC_INCLUDE_DIRS\b([^)]*)\)", re.DOTALL)
CMAKE_SRC_DIR = re.compile(r"\$\{CMAKE_CURRENT_SOURCE_DIR\}/src(?:/([A-Za-z0-9_./-]+))?")


def strip_comments(source: str) -> str:
    """Remove // and /* */ comments, keeping string literals and newlines."""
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
        elif source[i] == '"':
            j = i + 1
            while j < n and source[j] != '"' and source[j] != "\n":
                j += 2 if source[j] == "\\" else 1
            out.append(source[i : j + 1])
            i = j + 1
        else:
            out.append(source[i])
            i += 1
    return "".join(out)


def include_dirs(root: Path) -> list[str]:
    """server/src-relative directories of LUCE_SRC_INCLUDE_DIRS, in order ("" is server/src)."""
    text = re.sub(r"#[^\n]*", "", (root / CMAKE_FILE).read_text(encoding="utf-8"))
    m = SRC_INCLUDE_DIRS.search(text)
    if not m:
        raise SystemExit(
            f"check_model_isolation: no set(LUCE_SRC_INCLUDE_DIRS ...) in {CMAKE_FILE}"
        )
    return [(d.group(1) or "").rstrip("/") for d in CMAKE_SRC_DIR.finditer(m.group(1))]


def owner(rel: str) -> str | None:
    """The model a server/src-relative file belongs to, BUILDER, or None."""
    if rel in MODEL_FILES:
        return MODEL_FILES[rel]
    top = rel.split("/", 1)[0] if "/" in rel else ""
    if top in MODEL_DIRS or top == BUILDER:
        return top
    return None


class Tree:
    """The include graph of server/src."""

    def __init__(self, root: Path) -> None:
        self.src = (root / SRC).resolve()
        self.dirs = [self.src / d if d else self.src for d in include_dirs(root)]
        self._includes: dict[str, tuple[str, ...]] = {}

    def _inside(self, path: Path) -> str | None:
        if not path.is_file():
            return None
        p = path.resolve()
        return p.relative_to(self.src).as_posix() if p.is_relative_to(self.src) else None

    def resolve(self, including: str, name: str) -> str | None:
        """The server/src-relative file `#include "name"` in `including` opens, or None."""
        for base in [(self.src / including).parent, *self.dirs]:
            if (base / name).is_file():
                return self._inside(base / name)
        return None

    def includes(self, rel: str) -> tuple[str, ...]:
        """Files under server/src that `rel` includes, in order, each once."""
        if rel not in self._includes:
            code = strip_comments((self.src / rel).read_text(encoding="utf-8", errors="replace"))
            found = (self.resolve(rel, m.group(1)) for m in INCLUDE.finditer(code))
            self._includes[rel] = tuple(dict.fromkeys(f for f in found if f))
        return self._includes[rel]

    def reached(self, rel: str) -> set[str]:
        """Models other than its own that `rel` reaches through non-model files."""
        own = owner(rel)
        models: set[str] = set()
        seen = {rel}
        stack = [rel]
        while stack:
            for inc in self.includes(stack.pop()):
                if inc in seen:
                    continue
                seen.add(inc)
                o = owner(inc)
                if o is None:
                    stack.append(inc)
                elif o != BUILDER:
                    models.add(o)
        models.discard(own)
        return models

    def files(self) -> list[str]:
        return sorted(
            p.relative_to(self.src).as_posix()
            for p in self.src.rglob("*")
            if p.is_file() and p.suffix in SOURCE_SUFFIXES
        )


def scan(root: Path) -> dict[str, list[str]]:
    """{repo-relative path: sorted models reached} for every file that reaches one."""
    tree = Tree(root)
    out: dict[str, list[str]] = {}
    for rel in tree.files():
        if owner(rel) == BUILDER:
            continue
        models = tree.reached(rel)
        if models:
            out[f"{SRC}/{rel}"] = sorted(models)
    return out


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
            errors.append(f"{path}: reaches {have} other model(s) by #include ({what})")
        elif have < allowed:
            errors.append(
                f"{path}: reaches {have} other model(s), baseline {allowed}: "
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
        raise SystemExit(f"check_model_isolation: --base {ref} is not a commit in {root}")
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
    parser.add_argument("--list", action="store_true", help="print each file and its models")
    args = parser.parse_args(argv)

    root = Path(args.root)
    reached = scan(root)
    counts = {path: len(models) for path, models in reached.items()}
    if args.list:
        for path, models in reached.items():
            print(f"{path}: {', '.join(models)}")
        print(f"{len(reached)} file(s)")
        return 0
    baseline_file = root / BASELINE_PATH
    if args.write_baseline:
        baseline_file.parent.mkdir(parents=True, exist_ok=True)
        baseline_file.write_text(
            json.dumps(counts, indent=2, sort_keys=True) + "\n", encoding="utf-8"
        )
        print(f"wrote {BASELINE_PATH}: {sum(counts.values())} reach(es) in {len(counts)} file(s)")
        return 0

    baseline = json.loads(baseline_file.read_text(encoding="utf-8"))
    errors = compare(counts, baseline, read_baseline_at(args.base, root) if args.base else None)
    for e in errors:
        print(f"::error::{e}" if "GITHUB_ACTIONS" in os.environ else e)
    if not errors:
        print(
            f"model isolation: {sum(counts.values())} reach(es) in {len(counts)} file(s), at baseline"
        )
    return 1 if errors else 0


if __name__ == "__main__":
    sys.exit(main())
