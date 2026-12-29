"""Tests for check_new_tests.py, and the check of this tree."""

from __future__ import annotations

from pathlib import Path

import pytest
from check_new_tests import EXCEPTIONS, REPO, main, violations

GOOD = """#include <luci/testing/start.h>
int main() {
    const luci::testing::Start start;
    return start.run(make, cases);
}
"""
LISTS = """add_executable(one_test one.test.cpp)
add_test(NAME one COMMAND one_test)
"""
SOURCE = "new/luci/a/tests/one.test.cpp"


def write(root: Path, name: str, text: str = "") -> None:
    path = root / name
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text)


def tree(root: Path, lists: str = LISTS, source: str = GOOD) -> Path:
    write(
        root,
        "new/CMakeLists.txt",
        "if(LUCI_BUILD_TESTS)\n add_subdirectory(luci/a/tests)\nendif()\n",
    )
    write(root, "new/luci/a/tests/CMakeLists.txt", lists)
    write(root, SOURCE, source)
    return root


def test_this_tree() -> None:
    assert violations(REPO) == []


def test_a_registered_test(tmp_path: Path) -> None:
    assert violations(tree(tmp_path)) == []
    assert main(["--root", str(tmp_path)]) == 0


@pytest.mark.parametrize(
    "lists",
    [
        "set(cmd one_test dir)\nadd_executable(one_test one.test.cpp)\nadd_test(NAME one COMMAND ${cmd})\n",
        "foreach(name IN ITEMS one)\n"
        " add_executable(luci_${name} ${name}.test.cpp)\n"
        " add_test(NAME ${name} COMMAND luci_${name})\n"
        "endforeach()\n",
        "add_executable(one_test one.test.cpp)\n"
        'add_test(NAME one COMMAND "${CMAKE_COMMAND}" -DPROGRAM=$<TARGET_FILE:one_test>)\n',
    ],
)
def test_ways_to_register(tmp_path: Path, lists: str) -> None:
    assert violations(tree(tmp_path, lists)) == []


@pytest.mark.parametrize(
    "lists",
    [
        "",
        "add_executable(one_test one.test.cpp)\n",
        "add_executable(one_test EXCLUDE_FROM_ALL one.test.cpp)\nadd_test(NAME one COMMAND one_test)\n",
        "# add_executable(one_test one.test.cpp)\n# add_test(NAME one COMMAND one_test)\n",
        'add_executable(one_test one.test.cpp)\nif(LUCI_BACKEND STREQUAL "hip")\n'
        " add_test(NAME one COMMAND one_test)\nendif()\n",
    ],
)
def test_a_test_that_does_not_run(tmp_path: Path, lists: str) -> None:
    assert violations(tree(tmp_path, lists)) == [f"{SOURCE}: no test of CTest builds and runs it"]
    assert main(["--root", str(tmp_path)]) == 1


def test_a_folder_that_is_not_added(tmp_path: Path) -> None:
    write(tree(tmp_path), "new/CMakeLists.txt", "")
    assert violations(tmp_path) == [f"{SOURCE}: no test of CTest builds and runs it"]


def test_a_main_without_start(tmp_path: Path) -> None:
    tree(tmp_path, source="int main() { Check::that(true); }\n")
    assert violations(tmp_path) == [f"{SOURCE}: does not run through luci::testing::Start"]


@pytest.mark.parametrize(
    ("line", "what"),
    [
        ("assert(x);", "assert"),
        ("std::abort();", "abort"),
        ("try {", "try"),
        ("} catch (...) {", "catch"),
        ("std::exit(code);", "exit"),
        ("_Exit(code);", "exit"),
        ("throw Error();", "throw"),
        ("std::rethrow_exception(e);", "throw"),
        ("std::cerr << x;", "std::cerr"),
    ],
)
def test_forbidden(tmp_path: Path, line: str, what: str) -> None:
    helper = "new/tests/b/helper.cpp"
    write(tree(tmp_path), helper, f"\n{line}\n")
    assert violations(tmp_path) == [f"{helper}:2: {what}: only new/luci/testing/ ends a test"]


@pytest.mark.parametrize("line", ["return 1;", "return EXIT_FAILURE;"])
def test_a_literal_exit_code(tmp_path: Path, line: str) -> None:
    tree(tmp_path, source=f"{GOOD}{line}\n")
    number = GOOD.count("\n") + 1
    assert violations(tmp_path) == [
        f"{SOURCE}:{number}: a literal exit code: only new/luci/testing/ ends a test"
    ]


@pytest.mark.parametrize(
    "line",
    [
        "return 8;",
        "static_assert(true);",
        "// throw, try and abort",
        "/* std::cerr */",
        'say("return 1;");',
        "const int big = 1'000; const char c = 'x';",
        "return count;",
        "retry(entry);",
    ],
)
def test_allowed(tmp_path: Path, line: str) -> None:
    write(tree(tmp_path), "new/tests/b/helper.cpp", line + "\n")
    assert violations(tmp_path) == []


@pytest.mark.parametrize(
    "source",
    [
        "new/luci/testing/start.h",
        "new/luci/inkling2/tests/load_check.cpp",
        "new/luci/a/tests/x.probe.cpp",
        "new/luci/a/engine.cpp",
    ],
)
def test_who_may(tmp_path: Path, source: str) -> None:
    write(tree(tmp_path), source, "throw 1;\n")
    assert violations(tmp_path) == []


def test_every_exception_has_a_file() -> None:
    for pattern in EXCEPTIONS:
        assert list(REPO.glob(pattern if "/" in pattern else f"new/**/{pattern}")), pattern
