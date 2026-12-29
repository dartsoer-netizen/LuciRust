"""Tests for check_encapsulation.py (libclang from the `libclang` package, dev extra)."""

from __future__ import annotations

import json
import subprocess
from pathlib import Path

import pytest

pytest.importorskip("clang.cindex")

from check_encapsulation import (  # noqa: E402
    BASELINE_PATH,
    compare,
    count,
    is_cleanup_name,
    is_readiness_name,
    main,
    scan,
    unit_arguments,
)


def make_tree(root: Path, files: dict[str, str]) -> Path:
    """Sources under server/src and a compile_commands.json listing the .cpp files."""
    build = root / "build"
    build.mkdir(parents=True, exist_ok=True)
    entries = []
    for rel, text in files.items():
        p = root / "server/src" / rel
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(text, encoding="utf-8")
        if p.suffix == ".cpp":
            entries.append(
                {
                    "directory": str(build),
                    "command": f"sccache /usr/bin/c++ -std=c++20 -I{root / 'server/src'} -o x.o -c {p}",
                    "file": str(p),
                }
            )
    (build / "compile_commands.json").write_text(json.dumps(entries), encoding="utf-8")
    return build


def findings(root: Path, files: dict[str, str]) -> list[tuple[str, int, str, str]]:
    build = make_tree(root, files)
    found, _, errors = scan(build, root, None, None, 2)
    assert errors == []
    return [(f.path.removeprefix("server/src/"), f.line, f.category, f.what) for f in found]


def test_names() -> None:
    assert all(map(is_cleanup_name, ["free", "free_ring", "release_all", "destroy_x", "clear"]))
    assert not any(map(is_cleanup_name, ["freeze", "released", "clearance", "unfree_x"]))
    assert all(
        map(is_readiness_name, ["built", "built_", "m_loaded", "is_valid", "max_width_active_"])
    )
    assert not any(map(is_readiness_name, ["build", "rebuilt_count", "validity", "inactive_count"]))


def test_unit_arguments_drop_launcher_compiler_output_and_input() -> None:
    entry = {
        "directory": "/b",
        "command": "sccache /usr/bin/c++ -DX=1 -I/inc -MD -MT a.o -MF a.d -o a.o -c /s/a.cpp",
        "file": "/s/a.cpp",
    }
    assert unit_arguments(entry, "/rd") == ["-DX=1", "-I/inc", "-resource-dir", "/rd"]


def fake_compiler(root: Path, answer: str) -> Path:
    """A compiler that answers -print-file-name with `answer`."""
    path = root / "c++"
    path.write_text(f"#!/bin/sh\necho '{answer}'\n", encoding="utf-8")
    path.chmod(0o755)
    return path


@pytest.mark.parametrize("has_header", [True, False])
def test_unit_arguments_search_the_compilers_omp_h_last(tmp_path: Path, has_header: bool) -> None:
    header = tmp_path / "gcc/include/omp.h"
    header.parent.mkdir(parents=True)
    header.write_text("", encoding="utf-8")
    compiler = fake_compiler(tmp_path, str(header) if has_header else "include/omp.h")
    entry = {"directory": "/b", "command": f"{compiler} -fopenmp -c /s/a.cpp", "file": "/s/a.cpp"}
    found = ["-idirafter", str(header.parent)] if has_header else []
    assert unit_arguments(entry, None) == ["-fopenmp", *found]


def test_an_openmp_unit_parses_with_the_compilers_omp_h(tmp_path: Path) -> None:
    header = tmp_path / "gcc/include/omp.h"
    header.parent.mkdir(parents=True)
    header.write_text("int omp_get_max_threads(void);\n", encoding="utf-8")
    code = "#include <omp.h>\nstruct S { int n = omp_get_max_threads(); };\n"
    build = make_tree(tmp_path, {"a.cpp": code})
    database = build / "compile_commands.json"
    compiler = fake_compiler(tmp_path, str(header))
    text = database.read_text(encoding="utf-8")
    # -nostdinc: an omp.h installed on this machine must not stand in for the compiler's.
    text = text.replace("sccache /usr/bin/c++", f"{compiler} -nostdinc -fopenmp")
    database.write_text(text, encoding="utf-8")
    found, _, errors = scan(build, tmp_path, None, None, 1)
    assert errors == []
    assert [f.what for f in found] == ["n"]


def test_an_attribute_unknown_to_the_bindings_is_skipped(tmp_path: Path) -> None:
    code = "enum __attribute__((flag_enum)) E { one = 1 };\nstruct S { int n; };\n"
    found, _, errors = scan(make_tree(tmp_path, {"a.cpp": code}), tmp_path, None, None, 1)
    assert errors == []
    assert [f.what for f in found] == ["n"]


def test_public_data_members(tmp_path: Path) -> None:
    code = """
    struct Params { int a; float b; };
    class Owner {
    public:
        int exposed;
        static int counter;
        static const int k = 3;
        static constexpr int m = 4;
        int get() const { return hidden_; }
    private:
        int hidden_;
        static int private_counter_;
        union { int u_private; float f_private; };
    protected:
        int prot_;
    public:
        union { int u_public; };
    };
    void f() { struct Local { int x; } l; (void) l; }
    """
    got = [
        (line, what)
        for _, line, cat, what in findings(tmp_path, {"a.cpp": code})
        if cat == "public_data"
    ]
    assert [w for _, w in got] == ["a", "b", "exposed", "counter", "u_public", "x"]


def test_cleanup_functions_lambdas_and_calls(tmp_path: Path) -> None:
    files = {
        "pool.h": "struct Pool { void clear(); void release_all(); int size() const; };\nvoid free_pool(Pool & p);\n",
        "pool.cpp": (
            '#include "pool.h"\n'
            "void Pool::clear() {}\n"
            "void Pool::release_all() { clear(); }\n"
            "int Pool::size() const { return 0; }\n"
            "void free_pool(Pool & p) { p.release_all(); }\n"
        ),
        "use.cpp": (
            '#include "pool.h"\n'
            "void use(Pool & p) {\n"
            "    auto free_slots = [&] { p.clear(); };\n"
            "    auto clear_count = 0;\n"
            "    free_slots();\n"
            "    free_pool(p);\n"
            "    (void) clear_count;\n"
            "}\n"
        ),
    }
    got = [(f, line, what) for f, line, cat, what in findings(tmp_path, files) if cat == "cleanup"]
    assert sorted(got) == [
        ("pool.cpp", 2, "function clear"),
        ("pool.cpp", 3, "call clear"),
        ("pool.cpp", 3, "function release_all"),
        ("pool.cpp", 5, "call release_all"),
        ("pool.cpp", 5, "function free_pool"),
        ("use.cpp", 3, "call clear"),
        ("use.cpp", 3, "lambda free_slots"),
        ("use.cpp", 5, "call free_slots"),
        ("use.cpp", 6, "call free_pool"),
    ]


def test_readiness_flags(tmp_path: Path) -> None:
    code = """
    class Slot {
        bool built_ = false;
        bool weights_loaded = false;
        int active = 0;
        bool dirty_ = false;
    };
    void f() { bool loaded = true; (void) loaded; }
    """
    got = [what for _, _, cat, what in findings(tmp_path, {"a.cpp": code}) if cat == "readiness"]
    assert got == ["built_", "weights_loaded"]


def test_a_header_counts_once_and_outside_files_not_at_all(tmp_path: Path) -> None:
    (tmp_path / "ext").mkdir()
    (tmp_path / "ext/vendor.h").write_text("struct Vendor { int open; };\n")
    files = {
        "h.h": f'#include "{tmp_path}/ext/vendor.h"\nstruct H {{ int v; }};\n',
        "a.cpp": '#include "h.h"\n',
        "b.cpp": '#include "h.h"\n',
    }
    build = make_tree(tmp_path, files)
    found, covered, _ = scan(build, tmp_path, None, None, 2)
    assert count(found) == {"server/src/h.h": {"public_data": 1}}
    assert covered == {"server/src/h.h", "server/src/a.cpp", "server/src/b.cpp"}


@pytest.mark.parametrize(
    ("counts", "baseline", "covered", "base", "fails"),
    [
        ({"a": {"cleanup": 2}}, {"a": {"cleanup": 2}}, {"a"}, None, []),
        ({"a": {"cleanup": 3}}, {"a": {"cleanup": 2}}, {"a"}, None, ["a"]),
        ({"a": {"cleanup": 1}}, {"a": {"cleanup": 2}}, {"a"}, None, ["a"]),
        ({}, {"a": {"cleanup": 2}}, {"a"}, None, ["a"]),
        ({}, {"a": {"cleanup": 2}}, set(), None, []),  # not compiled in this configuration
        ({"a": {"readiness": 1}}, {"a": {"cleanup": 1}}, {"a"}, None, ["a", "a"]),
        ({"a": {"cleanup": 1}}, {"a": {"cleanup": 1}}, {"a"}, {"a": {"cleanup": 2}}, []),
        ({"a": {"cleanup": 3}}, {"a": {"cleanup": 3}}, {"a"}, {"a": {"cleanup": 2}}, ["a"]),
        ({"b": {"cleanup": 2}}, {"b": {"cleanup": 2}}, {"b"}, {"a": {"cleanup": 2}}, []),  # moved
        # One category does not pay for another.
        ({"b": {"cleanup": 2}}, {"b": {"cleanup": 2}}, {"b"}, {"a": {"public_data": 2}}, ["b"]),
    ],
)
def test_compare(counts, baseline, covered, base, fails) -> None:  # type: ignore[no-untyped-def]
    assert [e.split(":", 1)[0] for e in compare(counts, baseline, covered, base)] == fails


def git(root: Path, *args: str) -> None:
    subprocess.run(["git", *args], cwd=root, check=True, capture_output=True)


def test_a_planted_violation_fails(tmp_path: Path) -> None:
    build = make_tree(tmp_path, {"a.cpp": "class A { int x_; };\n"})
    args = ["-p", str(build), "--root", str(tmp_path), "-j", "1"]
    (tmp_path / ".github/ci").mkdir(parents=True)
    assert main([*args, "--write-baseline"]) == 0
    assert main(args) == 0
    for planted in (
        "struct A { int x_; };\n",
        "class A { bool built_; };\n",
        "void f() { auto free_all = [] {}; free_all(); }\n",
    ):
        make_tree(tmp_path, {"a.cpp": planted})
        assert main(args) == 1, planted


def test_main_against_a_base_commit(tmp_path: Path) -> None:
    git(tmp_path, "init", "-q")
    git(tmp_path, "config", "user.email", "ci@example.invalid")
    git(tmp_path, "config", "user.name", "ci")
    build = make_tree(tmp_path, {"a.cpp": "struct A { int x; };\n"})
    (tmp_path / ".github/ci").mkdir(parents=True)
    (tmp_path / BASELINE_PATH).write_text(json.dumps({"server/src/a.cpp": {"public_data": 1}}))
    git(tmp_path, "add", "-A")
    git(tmp_path, "commit", "-q", "-m", "base")
    args = ["-p", str(build), "--root", str(tmp_path), "--base", "HEAD", "-j", "1"]
    assert main(args) == 0
    make_tree(tmp_path, {"a.cpp": "struct A { int x; int y; };\n"})
    (tmp_path / BASELINE_PATH).write_text(json.dumps({"server/src/a.cpp": {"public_data": 2}}))
    assert main(args) == 1


def test_report_dir_writes_findings_and_baseline(tmp_path: Path) -> None:
    build = make_tree(tmp_path, {"a.cpp": "struct A { int x; bool built; };\n"})
    (tmp_path / ".github/ci").mkdir(parents=True)
    (tmp_path / BASELINE_PATH).write_text("{}")
    report = tmp_path / "report"
    args = ["-p", str(build), "--root", str(tmp_path), "-j", "1", "--report-dir", str(report)]
    assert main(args) == 1  # the findings are not in the empty baseline
    assert json.loads((report / "baseline.json").read_text()) == {
        "server/src/a.cpp": {"public_data": 2, "readiness": 1}
    }
    lines = (report / "findings.txt").read_text().splitlines()
    assert lines[:3] == [
        "server/src/a.cpp:1:16: public_data: x",
        "server/src/a.cpp:1:24: public_data: built",
        "server/src/a.cpp:1:24: readiness: built",
    ]
