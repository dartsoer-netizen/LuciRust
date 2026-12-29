"""Tests for check_manual_frees.py."""

from __future__ import annotations

import json
import subprocess
from pathlib import Path

import pytest
from check_manual_frees import (
    BASELINE_PATH,
    blank_comments_and_literals,
    compare,
    count_releases,
    main,
    scan,
)


def test_counts_every_release_call_outside_destructors() -> None:
    source = """
    void f(ggml_context * c, ggml_gallocr_t ga) {
        ggml_gallocr_free(ga);
        retire_cuda_graph_arena(be, c, nullptr, 0);
        ggml_free (c);
        ggml_backend_buffer_free(buf);
        ggml_backend_sched_free(s);
        ggml_backend_free(be);
        ggml_backend_event_free(ev);
    }
    """
    assert count_releases(source) == 7


def test_destructor_bodies_are_not_counted() -> None:
    source = """
    struct Holder {
        ~Holder() { ggml_free(ctx_); }
        virtual ~Holder2() noexcept override {
            auto drop = [&] { ggml_gallocr_free(ga_); };
            if (ga_) { drop(); }
        }
    };
    Arena::~Arena() noexcept(true) {
        retire_cuda_graph_arena(be_, ctx_.get(), nullptr, 0);
    }
    Arena::~Arena(void) { ggml_backend_buffer_free(buf_); }
    void after() { ggml_free(c); }
    """
    assert count_releases(source) == 1


def test_a_bitwise_not_call_is_not_a_destructor() -> None:
    source = "void f() { if (~mask()) { ggml_free(c); } }"
    assert count_releases(source) == 1


def test_comments_strings_and_other_names_are_ignored() -> None:
    source = """
    // ggml_free(c);
    /* ggml_gallocr_free(ga); */
    const char * s = "ggml_backend_free(be)";
    char q = '(';
    int n = 1'000;
    my_ggml_free(c);
    ggml_free_all(c);
    using deleter = decltype(&ggml_free);
    void g() { ggml_backend_free(be); }
    """
    assert count_releases(source) == 1


def test_blanking_keeps_offsets_and_newlines() -> None:
    source = 'a /* x\ny */ "s" // z\nb'
    blanked = blank_comments_and_literals(source)
    assert len(blanked) == len(source)
    assert blanked.count("\n") == source.count("\n")
    assert blanked.split() == ["a", "b"]


@pytest.mark.parametrize(
    ("counts", "baseline", "base", "fails"),
    [
        ({"a.cpp": 3}, {"a.cpp": 3}, None, []),
        ({"a.cpp": 4}, {"a.cpp": 3}, None, ["a.cpp"]),  # rose above its baseline
        ({"a.cpp": 2}, {"a.cpp": 3}, None, ["a.cpp"]),  # dropped without lowering it
        ({}, {"a.cpp": 3}, None, ["a.cpp"]),  # all gone, entry left behind
        ({"new.cpp": 1}, {}, None, ["new.cpp"]),  # a new file has any
        ({"a.cpp": 2}, {"a.cpp": 2}, {"a.cpp": 3}, []),  # lowered with the code
        ({"a.cpp": 4}, {"a.cpp": 4}, {"a.cpp": 3}, ["a.cpp"]),  # baseline raised
        ({"new.cpp": 1}, {"new.cpp": 1}, {}, ["new.cpp"]),  # raised from an implicit 0
        ({"a.cpp": 4}, {"a.cpp": 4}, None, []),  # no base baseline: the ratchet starts here
    ],
)
def test_compare(
    counts: dict[str, int], baseline: dict[str, int], base: dict[str, int] | None, fails: list[str]
) -> None:
    errors = compare(counts, baseline, base)
    assert [e.split(":", 1)[0] for e in errors] == fails


def write(root: Path, rel: str, text: str) -> None:
    path = root / rel
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding="utf-8")


def test_scan_covers_only_the_scoped_sources(tmp_path: Path) -> None:
    write(tmp_path, "server/src/inkling2/a.cpp", "void f() { ggml_free(c); ggml_free(d); }")
    write(tmp_path, "server/src/inkling2/ops/b.h", "inline void g() { ggml_gallocr_free(ga); }")
    write(tmp_path, "server/src/inkling2/c.cpp", "struct C { ~C() { ggml_free(c_); } };")
    write(tmp_path, "server/src/inkling2/notes.md", "ggml_free(c);")
    write(tmp_path, "server/src/common/graph/d.cpp", "void h() { ggml_backend_free(be); }")
    write(tmp_path, "server/src/qwen35/e.cpp", "void k() { ggml_free(c); }")
    assert scan(tmp_path) == {
        "server/src/common/graph/d.cpp": 1,
        "server/src/inkling2/a.cpp": 2,
        "server/src/inkling2/ops/b.h": 1,
    }


def git(root: Path, *args: str) -> None:
    subprocess.run(["git", *args], cwd=root, check=True, capture_output=True)


def test_main_against_a_base_commit(tmp_path: Path) -> None:
    git(tmp_path, "init", "-q")
    git(tmp_path, "config", "user.email", "ci@example.invalid")
    git(tmp_path, "config", "user.name", "ci")
    write(tmp_path, "server/src/inkling2/a.cpp", "void f() { ggml_free(c); ggml_free(d); }")
    write(tmp_path, BASELINE_PATH, json.dumps({"server/src/inkling2/a.cpp": 2}))
    git(tmp_path, "add", "-A")
    git(tmp_path, "commit", "-q", "-m", "base")
    root = ["--root", str(tmp_path), "--base", "HEAD"]
    assert main(root) == 0

    # One call goes and the baseline follows: allowed.
    write(tmp_path, "server/src/inkling2/a.cpp", "void f() { ggml_free(c); }")
    write(tmp_path, BASELINE_PATH, json.dumps({"server/src/inkling2/a.cpp": 1}))
    assert main(root) == 0

    # A call comes back with a raised baseline: refused.
    write(
        tmp_path,
        "server/src/inkling2/a.cpp",
        "void f() { ggml_free(c); ggml_free(d); ggml_free(e); }",
    )
    write(tmp_path, BASELINE_PATH, json.dumps({"server/src/inkling2/a.cpp": 3}))
    assert main(root) == 1

    # The file is split and both entries follow: allowed.
    write(tmp_path, "server/src/inkling2/a.cpp", "void f() { ggml_free(c); }")
    write(tmp_path, "server/src/inkling2/b.cpp", "void g() { ggml_free(d); }")
    split = {"server/src/inkling2/a.cpp": 1, "server/src/inkling2/b.cpp": 1}
    write(tmp_path, BASELINE_PATH, json.dumps(split))
    assert main(root) == 0


def test_write_baseline_matches_the_tree(tmp_path: Path) -> None:
    write(tmp_path, "server/src/inkling2/a.cpp", "void f() { ggml_free(c); }")
    assert main(["--root", str(tmp_path), "--write-baseline"]) == 0
    assert json.loads((tmp_path / BASELINE_PATH).read_text()) == {"server/src/inkling2/a.cpp": 1}
    assert main(["--root", str(tmp_path)]) == 0
