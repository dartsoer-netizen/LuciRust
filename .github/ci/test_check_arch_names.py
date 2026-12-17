"""Tests for check_arch_names.py."""

from __future__ import annotations

import json
import subprocess
from pathlib import Path

import pytest
from check_arch_names import BASELINE_PATH, compare, main, named_tokens, scan

REPO = Path(__file__).resolve().parents[2]


def test_identifiers_and_literals_count_once_each() -> None:
    source = """
    struct Qwen35Weights;
    int ds4_seq_len = 0;
    const char * env = "LUCE_DS4_PAGED";
    const char * arch = "qwen3";
    void load_qwen35_qwen3_pair();
    auto s = u8"gemma4";
    """
    assert named_tokens(source) == [
        "Qwen35Weights",
        "ds4_seq_len",
        '"LUCE_DS4_PAGED"',
        '"qwen3"',
        "load_qwen35_qwen3_pair",
        'u8"gemma4"',
    ]


def test_every_name_matches_case_insensitively() -> None:
    names = "QWEN3 Qwen35 qwen4exp BailingMoe DeepSeek4 DS4 Gemma Laguna INKLING2 Moss"
    assert len(named_tokens(names)) == 10


def test_comments_and_includes_are_ignored() -> None:
    source = """
    // qwen35 in a comment
    /* deepseek4 in a block
       comment */
    #include "qwen35/qwen35_backend.h"
    #  include "laguna_internal.h"
    int plain = 0;  // gemma4
    char c = 'q';
    int n = 1'000;
    """
    assert named_tokens(source) == []


@pytest.mark.parametrize(
    ("counts", "baseline", "base", "fails"),
    [
        ({"a.cpp": 2}, {"a.cpp": 2}, None, []),
        ({"a.cpp": 3}, {"a.cpp": 2}, None, ["a.cpp"]),
        ({"a.cpp": 1}, {"a.cpp": 2}, None, ["a.cpp"]),
        ({}, {"a.cpp": 2}, None, ["a.cpp"]),
        ({"new.cpp": 1}, {}, None, ["new.cpp"]),
        ({"a.cpp": 1}, {"a.cpp": 1}, {"a.cpp": 2}, []),
        ({"a.cpp": 3}, {"a.cpp": 3}, {"a.cpp": 2}, ["a.cpp"]),
    ],
)
def test_compare(
    counts: dict[str, int], baseline: dict[str, int], base: dict[str, int] | None, fails: list[str]
) -> None:
    assert [e.split(":", 1)[0] for e in compare(counts, baseline, base)] == fails


def write(root: Path, rel: str, text: str) -> None:
    path = root / rel
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding="utf-8")


def test_scan_covers_common_pflash_and_placement_only(tmp_path: Path) -> None:
    write(tmp_path, "server/src/common/a.cpp", 'auto x = "qwen35";')
    write(tmp_path, "server/src/common/sub/b.h", "struct LagunaThing;")
    write(tmp_path, "server/src/pflash/c.cpp", "int ds4_x;")
    write(tmp_path, "server/src/placement/d.h", "bool arch_is_deepseek4_family();")
    write(tmp_path, "server/src/builder/e.cpp", 'auto y = "qwen35";')
    write(tmp_path, "server/src/qwen35/f.cpp", "int qwen35_z;")
    write(tmp_path, "server/src/common/notes.md", "qwen35")
    assert {p: len(t) for p, t in scan(tmp_path).items()} == {
        "server/src/common/a.cpp": 1,
        "server/src/common/sub/b.h": 1,
        "server/src/pflash/c.cpp": 1,
        "server/src/placement/d.h": 1,
    }


def git(root: Path, *args: str) -> None:
    subprocess.run(["git", *args], cwd=root, check=True, capture_output=True)


def test_a_planted_violation_fails(tmp_path: Path) -> None:
    write(tmp_path, "server/src/common/a.cpp", "int x;")
    assert main(["--root", str(tmp_path), "--write-baseline"]) == 0
    assert main(["--root", str(tmp_path)]) == 0
    write(tmp_path, "server/src/common/a.cpp", 'int x; auto a = "inkling2";')
    assert main(["--root", str(tmp_path)]) == 1


def test_main_against_a_base_commit(tmp_path: Path) -> None:
    git(tmp_path, "init", "-q")
    git(tmp_path, "config", "user.email", "ci@example.invalid")
    git(tmp_path, "config", "user.name", "ci")
    write(tmp_path, "server/src/common/a.cpp", "int ds4_a;")
    write(tmp_path, BASELINE_PATH, json.dumps({"server/src/common/a.cpp": 1}))
    git(tmp_path, "add", "-A")
    git(tmp_path, "commit", "-q", "-m", "base")
    root = ["--root", str(tmp_path), "--base", "HEAD"]
    assert main(root) == 0
    write(tmp_path, "server/src/common/a.cpp", "int ds4_a; int ds4_b;")
    write(tmp_path, BASELINE_PATH, json.dumps({"server/src/common/a.cpp": 2}))
    assert main(root) == 1


def test_the_repository_is_at_its_baseline() -> None:
    assert main(["--root", str(REPO)]) == 0
