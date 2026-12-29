#!/usr/bin/env python3
"""Require that every test of new/ runs and can only fail through its wrappers.

- every new/**/*.test.cpp is a source of a program that a CMakeLists.txt reached
  from new/CMakeLists.txt builds and registers with add_test, outside any
  condition but LUCI_BUILD_TESTS;
- every *.test.cpp, and every file of a test folder with a main, starts through
  luci::testing::Start;
- test code (new/tests/ and the tests/ folders of new/) does not end or judge a
  test on its own: see FORBIDDEN. Only new/luci/testing/ may.

EXCEPTIONS names the files that are not tests, each with its reason.

Usage: check_new_tests.py [--root DIR]
"""

from __future__ import annotations

import argparse
import fnmatch
import os
import re
import sys
from collections.abc import Iterator
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
SUFFIXES = (".c", ".cc", ".cpp", ".cxx", ".h", ".hh", ".hpp", ".hxx", ".inl")
TESTING = "new/luci/testing/"

FORBIDDEN = {
    "assert": r"\bassert\s*\(",
    "abort": r"\babort\b",
    "try": r"\btry\b",
    "catch": r"\bcatch\b",
    "exit": r"\b(?:exit|_exit|_Exit|quick_exit)\s*\(",
    "throw": r"\bthrow\b|\brethrow_exception\b",
    "std::cerr": r"\bcerr\b",
}
# Forbidden in a file with a main: elsewhere a number is not an exit code.
EXIT_CODE = ("a literal exit code", r"\breturn\s+(?:-?\d+|EXIT_SUCCESS|EXIT_FAILURE)\s*;")

# A pattern of a path, and why these files may do what FORBIDDEN names and have
# no test of CTest.
EXCEPTIONS = {
    "new/luci/inkling2/tests/load_check.cpp": "a tool run by hand on a real model file",
    "*.probe.cpp": "the compiler is the check: it must refuse, or accept, the source",
}

# Comments and literals, whose words are not code. An apostrophe after a digit
# separates digits.
NOT_CODE = re.compile(
    r'//[^\n]*|/\*.*?\*/|R"(\w*)\(.*?\)\1"|"(?:\\.|[^"\\\n])*"'
    r"|(?<![0-9a-fA-F])'(?:\\.|[^'\\\n])*'",
    re.DOTALL,
)
CMAKE_TOKEN = re.compile(r'#[^\n]*|"(?:\\.|[^"\\])*"|[()]|[^\s()#"]+')


def code(text: str) -> str:
    """`text` without comments and literals, its lines where they were."""
    return NOT_CODE.sub(lambda match: "\n" * match[0].count("\n"), text)


def sources(root: Path) -> Iterator[str]:
    """The C and C++ files of new/, relative to `root`."""
    for directory, subdirectories, names in os.walk(root / "new"):
        relative = Path(directory).relative_to(root).as_posix()
        if relative == "new":
            subdirectories[:] = [
                d for d in subdirectories if d != "deps" and not d.startswith("build")
            ]
        subdirectories.sort()
        for name in sorted(names):
            if name.endswith(SUFFIXES):
                yield f"{relative}/{name}"


def commands(text: str) -> list[tuple[str, list[str]]]:
    """The commands of a CMakeLists.txt. A quoted argument keeps its quotes."""
    tokens = [t for t in CMAKE_TOKEN.findall(text) if not t.startswith("#")]
    found: list[tuple[str, list[str]]] = []
    position = 0
    while position + 1 < len(tokens):
        if tokens[position + 1] != "(":
            position += 1
            continue
        name, depth, arguments = tokens[position].lower(), 1, []
        position += 2
        while position < len(tokens):
            depth += {"(": 1, ")": -1}.get(tokens[position], 0)
            if depth == 0:
                break
            arguments.append(tokens[position])
            position += 1
        position += 1
        found.append((name, arguments))
    return found


class Build:
    """The programs and tests that the CMake files of new/ declare."""

    def __init__(self, root: Path) -> None:
        self.root = root
        self.programs: dict[str, list[str]] = {}
        self.tested: list[str] = []
        self.variables: dict[str, list[str]] = {}
        self.read("new")

    def expand(self, arguments: list[str]) -> list[str]:
        values: list[str] = []
        for argument in arguments:
            quoted = argument.startswith('"')
            text = argument.strip('"')
            whole = re.fullmatch(r"\$\{(\w+)\}", text)
            if whole and not quoted:
                values += self.variables.get(whole[1], [text])
                continue
            values.append(
                re.sub(
                    r"\$\{(\w+)\}",
                    lambda m: ";".join(self.variables.get(m[1], [m[0]])),
                    text,
                )
            )
        return values

    def read(self, directory: str) -> None:
        lists = self.root / directory / "CMakeLists.txt"
        if lists.is_file():
            self.run(directory, commands(lists.read_text(encoding="utf-8")), [])

    def run(
        self, directory: str, body: list[tuple[str, list[str]]], conditions: list[bool]
    ) -> None:
        position = 0
        while position < len(body):
            name, raw = body[position]
            position += 1
            if name == "foreach":
                end, depth = position, 1
                while end < len(body):
                    depth += {"foreach": 1, "endforeach": -1}.get(body[end][0], 0)
                    if depth == 0:
                        break
                    end += 1
                variable, *items = raw
                if items[:2] == ["IN", "ITEMS"]:
                    items = items[2:]
                for item in self.expand(items):
                    self.variables[variable] = [item]
                    self.run(directory, body[position:end], conditions)
                position = end + 1
            elif name == "if":
                conditions.append(raw != ["LUCI_BUILD_TESTS"])
            elif name == "endif":
                conditions.pop()
            else:
                self.declare(directory, name, self.expand(raw), conditions)

    def declare(self, directory: str, name: str, values: list[str], conditions: list[bool]) -> None:
        if name == "set" and values:
            self.variables[values[0]] = values[1:]
        if any(conditions):
            return
        if name == "add_subdirectory" and not values[0].startswith("deps/"):
            self.read(f"{directory}/{values[0]}")
        elif name == "add_executable" and "EXCLUDE_FROM_ALL" not in values:
            self.programs[values[0]] = [f"{directory}/{v}" for v in values[1:]]
        elif name == "add_test" and "COMMAND" in values:
            self.tested += values[values.index("COMMAND") + 1 :]

    def tested_sources(self) -> set[str]:
        """The sources of the programs that a test runs."""
        return {
            source
            for program, files in self.programs.items()
            if program in self.tested or f"$<TARGET_FILE:{program}>" in " ".join(self.tested)
            for source in files
        }


def excepted(source: str) -> bool:
    return any(fnmatch.fnmatch(source, pattern) for pattern in EXCEPTIONS)


def is_test_code(source: str) -> bool:
    in_folder = source.startswith("new/tests/") or "/tests/" in source
    return in_folder and not source.startswith(TESTING) and not excepted(source)


def problems(root: Path, source: str, tested: set[str]) -> Iterator[str]:
    text = code((root / source).read_text(encoding="utf-8", errors="replace"))
    is_test = source.endswith(".test.cpp")
    if is_test and source not in tested:
        yield f"{source}: no test of CTest builds and runs it"
    in_tests = source.startswith("new/tests/") or "/tests/" in source
    has_main = in_tests and re.search(r"\bint\s+main\s*\(", text)
    if (is_test or has_main) and not excepted(source):
        if not re.search(r"\bluci::testing::Start\b", text) or ".run(" not in text:
            yield f"{source}: does not run through luci::testing::Start"
    if not is_test_code(source):
        return
    forbidden = [*FORBIDDEN.items(), *([EXIT_CODE] if has_main else [])]
    for number, line in enumerate(text.split("\n"), 1):
        for what, pattern in forbidden:
            if re.search(pattern, line):
                yield f"{source}:{number}: {what}: only {TESTING} ends a test"


def violations(root: Path) -> list[str]:
    tested = Build(root).tested_sources()
    return [problem for source in sources(root) for problem in problems(root, source, tested)]


def main(arguments: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--root", type=Path, default=REPO)
    root = parser.parse_args(arguments).root
    found = violations(root)
    for problem in found:
        print(problem, file=sys.stderr)
    return 1 if found else 0


if __name__ == "__main__":
    sys.exit(main())
