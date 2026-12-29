#!/usr/bin/env python3
"""Reject includes that cross between new/ and server/.

new/ and server/ share no code (new/docs/architecture.md, invariant 1). The
compiler accepts a path with "../" or through a wide include root, so the text
of every #include is checked:

- new/ may not use "..", may not reach into server/, and may not name a header
  through deps/, which would get past the CMake rule that hides ggml;
- in new/luci/, only the ggml wrappers (graph/ggml/ and graph/tensor.cpp) may
  include a ggml header, and two tests: graph/tests/ggml_header.probe.cpp tests
  this, inkling2/tests/kernel_numbers.test.cpp compares the kernel numbers;
- nothing in new/luci/ outside c_api/ includes c_api/, and c_api/ includes no
  wrapper of graph/ggml/: it is on top of inkling2/;
- server/ may not include anything of new/.

new/deps/ is vendored and not scanned. Neither are build directories, the
build*/ directories directly under new/ and server/.

Usage: check_new_boundary.py [--root DIR]
"""

from __future__ import annotations

import argparse
import os
import posixpath
import re
import sys
from collections.abc import Iterator
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
SUFFIXES = (".c", ".cc", ".cpp", ".cu", ".cuh", ".cxx", ".h", ".hh", ".hip", ".hpp", ".hxx", ".inl")
INCLUDE = re.compile(r'^\s*#\s*(?:include|include_next|import)\s*[<"]([^>"]+)[>"]')
# The include roots of server/ that new/ code could name a header from.
SERVER_ROOTS = ("server", "server/src", "server/include")


def sources(root: Path, tree: str) -> Iterator[str]:
    """The C, C++ and GPU sources under `tree`, relative to `root`."""
    for directory, subdirectories, names in os.walk(root / tree):
        relative = Path(directory).relative_to(root).as_posix()
        if relative == tree:
            subdirectories[:] = [d for d in subdirectories if not d.startswith("build")]
        if relative == "new":
            subdirectories[:] = [d for d in subdirectories if d != "deps"]
        subdirectories.sort()
        for name in sorted(names):
            if name.endswith(SUFFIXES):
                yield f"{relative}/{name}"


def includes(path: Path) -> Iterator[tuple[int, str]]:
    text = path.read_text(encoding="utf-8", errors="replace")
    for number, line in enumerate(text.splitlines(), 1):
        if match := INCLUDE.match(line):
            yield number, match[1].replace("\\", "/")


def beside(source: str, include: str) -> str:
    """Where `include` points when read from the directory of `source`."""
    return posixpath.normpath(posixpath.join(posixpath.dirname(source), include))


# Where new/luci/ may see ggml.
SEES_GGML = re.compile(
    r"new/luci/(graph/ggml/|graph/tensor\.cpp$|graph/tests/ggml_header\.probe\.cpp$"
    r"|inkling2/tests/kernel_numbers\.test\.cpp$)"
)


C_API = "new/luci/c_api/"


def direction_problem(source: str, include: str) -> str | None:
    """Keeps c_api/ on top: it includes inkling2/, nothing includes it."""
    # The file `include` names, written from the root or beside the source.
    targets = (posixpath.join("new", include), beside(source, include))
    if source.startswith(C_API):
        if any(target.startswith("new/luci/graph/ggml/") for target in targets):
            return "c_api includes no wrapper of graph/ggml/"
    elif source.startswith("new/luci/") and any(t.startswith(C_API) for t in targets):
        return "only c_api includes c_api"
    return None


def new_problem(root: Path, source: str, include: str) -> str | None:
    if ".." in include.split("/"):
        return 'new/ includes are written from the root, without ".."'
    if include.startswith("deps/"):
        return "a path through deps/ gets past the rule that hides ggml"
    if include.startswith("server/"):
        return "new/ includes server/"
    header = posixpath.basename(include)
    if header.startswith(("ggml", "gguf")) and source.startswith("new/luci/"):
        if not SEES_GGML.match(source):
            return "ggml is included only by its wrappers"
    if problem := direction_problem(source, include):
        return problem
    own = (beside(source, include), posixpath.join("new", include))
    if any((root / path).is_file() for path in own):
        return None
    if any((root / server / include).is_file() for server in SERVER_ROOTS):
        return "new/ includes a header of server/"
    return None


def server_problem(source: str, include: str) -> str | None:
    # Every public header of new/ is under luci/.
    if include.startswith(("new/", "luci/")) or beside(source, include).startswith("new/"):
        return "server/ includes new/"
    return None


def violations(root: Path) -> list[str]:
    found = []
    for tree in ("new", "server"):
        for source in sources(root, tree):
            for number, include in includes(root / source):
                if tree == "new":
                    problem = new_problem(root, source, include)
                else:
                    problem = server_problem(source, include)
                if problem:
                    found.append(f"{source}:{number}: {include}: {problem}")
    return found


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n", 1)[0])
    parser.add_argument("--root", type=Path, default=REPO)
    args = parser.parse_args(argv)
    found = violations(args.root)
    for line in found:
        print(line)
    print(f"{len(found)} includes break the include rules of new/ and server/", file=sys.stderr)
    return 1 if found else 0


if __name__ == "__main__":
    sys.exit(main())
