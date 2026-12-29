#!/usr/bin/env python3
"""Ratchet on the model directories each file under server/src reaches by #include.

Rule: entry points -> builder/ -> models -> common/. Outside builder/, a file
reaches no model other than its own, whether it includes the model's header
directly or through other non-model files.

For every C/C++/CUDA/HIP file under server/src this counts the model
directories it reaches and compares the counts with BASELINE_PATH:

1. A file whose count rises above its baseline fails; a file the baseline does
   not list has a baseline of 0, so a new file fails with any reach.
2. A file whose count drops below its baseline fails until the baseline is
   lowered in the same change, so the baseline always matches the tree.
3. With --base, a baseline entry higher than the one at the base commit fails,
   unless the total of its directory did not rise: moved code takes its entries
   along (ratchet.py). A base without a baseline file sets no limit.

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
- A renamed or moved file is a new file: move its baseline entry too.

With --scope new, the same is counted in new/luci and new/tests, with a baseline
of their own. There, includes are quoted or angled and resolve from new/; a
model is a folder of new/luci other than graph/, testing/ and c_api/, and owns
tests/<model>_*/; c_api/ takes the place of builder/.

Usage: check_model_isolation.py [--base REF]      (check)
       check_model_isolation.py --write-baseline  (rewrite the baseline from the tree)
       check_model_isolation.py --list            (each file and the models it reaches)
       Each also takes --scope server|new (default: server).
"""

from __future__ import annotations

import argparse
import json
import os
import re
import subprocess
import sys
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path

from ratchet import raised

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

# new/: c_api/ is the entry point that may reach a model (new/docs/architecture.md,
# "The program"). Every other folder of new/luci that is not shared is a model.
NEW_ENTRY = "c_api"
NEW_SHARED = frozenset({"graph", "testing"})

# The group "opener" tells a quoted include from an angled one.
INCLUDE = re.compile(r'^[ \t]*#[ \t]*include[ \t]*(?P<opener>")(?P<name>[^"]+)"', re.MULTILINE)
ANY_INCLUDE = re.compile(
    r'^[ \t]*#[ \t]*include[ \t]*(?P<opener>["<])(?P<name>[^">]+)[">]', re.MULTILINE
)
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


def owner(rel: str, models: frozenset[str] = MODEL_DIRS) -> str | None:
    """The model a server/src-relative file belongs to, BUILDER, or None."""
    if rel in MODEL_FILES:
        return MODEL_FILES[rel]
    top = rel.split("/", 1)[0] if "/" in rel else ""
    if top in models or top == BUILDER:
        return top
    return None


def new_models(root: Path) -> frozenset[str]:
    """The folders of new/luci that are neither shared nor the entry point."""
    folders = {p.name for p in (root / "new/luci").iterdir() if p.is_dir()}
    return frozenset(folders - NEW_SHARED - {NEW_ENTRY})


def new_owner(rel: str, models: frozenset[str]) -> str | None:
    """The model a new/-relative file belongs to, NEW_ENTRY, or None.

    A model owns luci/<model>/ and tests/<model>_*/, its own tests.
    """
    parts = rel.split("/")
    if len(parts) < 3:
        return None
    top, folder = parts[0], parts[1]
    if top == "luci":
        return folder if folder == NEW_ENTRY or folder in models else None
    # The longest name, should the name of one model begin another's.
    return max((m for m in models if folder.startswith(f"{m}_")), key=len, default=None)


@dataclass(frozen=True)
class Scope:
    """What differs between the trees that the check reads."""

    src: str  # paths and include directories are relative to it
    roots: tuple[str, ...]  # the scanned directories under src
    include: re.Pattern[str]
    include_dirs: Callable[[Path], list[str]]
    models: Callable[[Path], frozenset[str]]
    owner: Callable[[str, frozenset[str]], str | None]
    entry: str  # reaches models on purpose: neither counted nor followed
    baseline: str


SERVER = Scope(
    SRC, ("",), INCLUDE, include_dirs, lambda _: MODEL_DIRS, owner, BUILDER, BASELINE_PATH
)
NEW = Scope(
    "new",
    ("luci", "tests"),
    ANY_INCLUDE,
    lambda _: [""],
    new_models,
    new_owner,
    NEW_ENTRY,
    ".github/ci/model_isolation_baseline_new.json",
)
SCOPE_TABLE = {"server": SERVER, "new": NEW}


class Tree:
    """The include graph of one scope."""

    def __init__(self, root: Path, scope: Scope = SERVER) -> None:
        self.scope = scope
        self.src = (root / scope.src).resolve()
        self.dirs = [self.src / d if d else self.src for d in scope.include_dirs(root)]
        self.models = scope.models(root)
        self._includes: dict[str, tuple[str, ...]] = {}

    def owner(self, rel: str) -> str | None:
        return self.scope.owner(rel, self.models)

    def _inside(self, path: Path) -> str | None:
        if not path.is_file():
            return None
        p = path.resolve()
        return p.relative_to(self.src).as_posix() if p.is_relative_to(self.src) else None

    def resolve(self, including: str, name: str, opener: str = '"') -> str | None:
        """The file under src that including `name` from `including` opens, or None.

        Only a quoted include is searched next to the including file.
        """
        local = [(self.src / including).parent] if opener == '"' else []
        for base in [*local, *self.dirs]:
            if (base / name).is_file():
                return self._inside(base / name)
        return None

    def includes(self, rel: str) -> tuple[str, ...]:
        """Files under src that `rel` includes, in order, each once."""
        if rel not in self._includes:
            code = strip_comments((self.src / rel).read_text(encoding="utf-8", errors="replace"))
            found = (
                self.resolve(rel, m["name"], m["opener"]) for m in self.scope.include.finditer(code)
            )
            self._includes[rel] = tuple(dict.fromkeys(f for f in found if f))
        return self._includes[rel]

    def reached(self, rel: str) -> set[str]:
        """Models other than its own that `rel` reaches through non-model files."""
        own = self.owner(rel)
        models: set[str] = set()
        seen = {rel}
        stack = [rel]
        while stack:
            for inc in self.includes(stack.pop()):
                if inc in seen:
                    continue
                seen.add(inc)
                o = self.owner(inc)
                if o is None:
                    stack.append(inc)
                elif o != self.scope.entry:
                    models.add(o)
        models.discard(own)
        return models

    def files(self) -> list[str]:
        return sorted(
            p.relative_to(self.src).as_posix()
            for directory in self.scope.roots
            for p in (self.src / directory).rglob("*")
            if p.is_file() and p.suffix in SOURCE_SUFFIXES
        )


def scan(root: Path, scope: Scope = SERVER) -> dict[str, list[str]]:
    """{repo-relative path: sorted models reached} for every file that reaches one."""
    tree = Tree(root, scope)
    out: dict[str, list[str]] = {}
    for rel in tree.files():
        if tree.owner(rel) == scope.entry:
            continue
        models = tree.reached(rel)
        if models:
            out[f"{scope.src}/{rel}"] = sorted(models)
    return out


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
            errors.append(f"{path}: reaches {have} other model(s) by #include ({what})")
        elif have < allowed:
            errors.append(
                f"{path}: reaches {have} other model(s), baseline {allowed}: "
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
        raise SystemExit(f"check_model_isolation: --base {ref} is not a commit in {root}")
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
    parser.add_argument("--list", action="store_true", help="print each file and its models")
    parser.add_argument(
        "--scope", choices=SCOPE_TABLE, default="server", help="tree to check (default: server)"
    )
    args = parser.parse_args(argv)

    root = Path(args.root)
    scope = SCOPE_TABLE[args.scope]
    reached = scan(root, scope)
    counts = {path: len(models) for path, models in reached.items()}
    if args.list:
        for path, models in reached.items():
            print(f"{path}: {', '.join(models)}")
        print(f"{len(reached)} file(s)")
        return 0
    baseline_file = root / scope.baseline
    if args.write_baseline:
        baseline_file.parent.mkdir(parents=True, exist_ok=True)
        baseline_file.write_text(
            json.dumps(counts, indent=2, sort_keys=True) + "\n", encoding="utf-8"
        )
        print(f"wrote {scope.baseline}: {sum(counts.values())} reach(es) in {len(counts)} file(s)")
        return 0

    baseline = json.loads(baseline_file.read_text(encoding="utf-8"))
    base = read_baseline_at(args.base, root, scope.baseline) if args.base else None
    errors = compare(counts, baseline, base, scope.baseline)
    for e in errors:
        print(f"::error::{e}" if "GITHUB_ACTIONS" in os.environ else e)
    if not errors:
        print(
            f"model isolation: {sum(counts.values())} reach(es) in {len(counts)} file(s), at baseline"
        )
    return 1 if errors else 0


if __name__ == "__main__":
    sys.exit(main())
