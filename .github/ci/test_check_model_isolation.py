"""Tests for check_model_isolation.py."""

from __future__ import annotations

import json
import subprocess
from pathlib import Path

import pytest
from check_model_isolation import BASELINE_PATH, compare, include_dirs, main, scan

REPO = Path(__file__).resolve().parents[2]

CMAKE = """
# set(LUCE_SRC_INCLUDE_DIRS ${CMAKE_CURRENT_SOURCE_DIR}/src/gemma4)
set(LUCE_SRC_INCLUDE_DIRS
    ${CMAKE_CURRENT_SOURCE_DIR}/src
    ${CMAKE_CURRENT_SOURCE_DIR}/src/common
    ${CMAKE_CURRENT_SOURCE_DIR}/src/qwen35
    ${CMAKE_CURRENT_SOURCE_DIR}/src/laguna
)
target_include_directories(t PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/src/inkling2)
"""


def make_tree(root: Path, files: dict[str, str]) -> Path:
    (root / "server").mkdir(parents=True, exist_ok=True)
    (root / "server/CMakeLists.txt").write_text(CMAKE, encoding="utf-8")
    for rel, text in files.items():
        p = root / "server/src" / rel
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(text, encoding="utf-8")
    return root


def test_include_dirs_are_luce_src_include_dirs_in_order(tmp_path: Path) -> None:
    make_tree(tmp_path, {})
    assert include_dirs(tmp_path) == ["", "common", "qwen35", "laguna"]


def test_bare_names_resolve_through_the_include_dirs(tmp_path: Path) -> None:
    make_tree(
        tmp_path,
        {
            "common/a.cpp": '#include "qwen35_backend.h"\n',
            "qwen35/qwen35_backend.h": "",
        },
    )
    assert scan(tmp_path) == {"server/src/common/a.cpp": ["qwen35"]}


def test_the_including_directory_wins_over_the_include_dirs(tmp_path: Path) -> None:
    make_tree(
        tmp_path,
        {
            "common/a.cpp": '#include "util.h"\n',
            "common/util.h": "",
            "qwen35/util.h": "",
        },
    )
    assert scan(tmp_path) == {}


def test_the_first_include_dir_wins(tmp_path: Path) -> None:
    # common precedes qwen35 in LUCE_SRC_INCLUDE_DIRS.
    make_tree(
        tmp_path,
        {
            "server/a.cpp": '#include "util.h"\n',
            "common/util.h": "",
            "qwen35/util.h": "",
        },
    )
    assert scan(tmp_path) == {}


def test_models_are_reached_through_non_model_files(tmp_path: Path) -> None:
    make_tree(
        tmp_path,
        {
            "common/a.cpp": '#include "common/b.h"\n',
            "common/b.h": '#include "c.h"\n',
            "common/c.h": '#include "laguna/laguna_x.h"\n#include "b.h"\n',
            "laguna/laguna_x.h": "",
        },
    )
    assert scan(tmp_path) == {
        "server/src/common/a.cpp": ["laguna"],
        "server/src/common/b.h": ["laguna"],
        "server/src/common/c.h": ["laguna"],
    }


def test_model_files_and_builder_stop_the_walk(tmp_path: Path) -> None:
    make_tree(
        tmp_path,
        {
            "server/main.cpp": '#include "builder/factory.h"\n#include "gemma4/g.h"\n',
            "builder/factory.h": '#include "qwen35/q.h"\n',
            "gemma4/g.h": '#include "laguna/l.h"\n',
            "qwen35/q.h": "",
            "laguna/l.h": "",
        },
    )
    assert scan(tmp_path) == {
        "server/src/gemma4/g.h": ["laguna"],
        "server/src/server/main.cpp": ["gemma4"],
    }


def test_root_internal_h_belongs_to_qwen35(tmp_path: Path) -> None:
    make_tree(
        tmp_path,
        {
            "common/a.h": '#include "internal.h"\n',
            "qwen35/q.cpp": '#include "internal.h"\n',
            "errors.cpp": '#include "internal.h"\n',
            "internal.h": '#include "laguna/l.h"\n',
            "laguna/l.h": "",
        },
    )
    assert scan(tmp_path) == {
        "server/src/common/a.h": ["qwen35"],
        "server/src/errors.cpp": ["qwen35"],
        "server/src/internal.h": ["laguna"],
    }


def test_comments_angle_brackets_and_missing_files_are_not_followed(tmp_path: Path) -> None:
    make_tree(
        tmp_path,
        {
            "common/a.cpp": (
                '// #include "qwen35/q.h"\n'
                '/* #include "qwen35/q.h" */\n'
                "#include <qwen35/q.h>\n"
                '#include "ggml.h"\n'
            ),
            "qwen35/q.h": "",
        },
    )
    assert scan(tmp_path) == {}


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
        ({"a.cpp": 3}, {"a.cpp": 3}, None, []),
    ],
)
def test_compare(
    counts: dict[str, int], baseline: dict[str, int], base: dict[str, int] | None, fails: list[str]
) -> None:
    assert [e.split(":", 1)[0] for e in compare(counts, baseline, base)] == fails


def git(root: Path, *args: str) -> None:
    subprocess.run(["git", *args], cwd=root, check=True, capture_output=True)


def test_a_planted_violation_fails(tmp_path: Path) -> None:
    make_tree(tmp_path, {"common/a.cpp": "", "laguna/l.h": ""})
    assert main(["--root", str(tmp_path), "--write-baseline"]) == 0
    assert main(["--root", str(tmp_path)]) == 0
    (tmp_path / "server/src/common/a.cpp").write_text('#include "laguna/l.h"\n')
    assert main(["--root", str(tmp_path)]) == 1


def test_main_against_a_base_commit(tmp_path: Path) -> None:
    git(tmp_path, "init", "-q")
    git(tmp_path, "config", "user.email", "ci@example.invalid")
    git(tmp_path, "config", "user.name", "ci")
    make_tree(tmp_path, {"common/a.cpp": '#include "laguna/l.h"\n', "laguna/l.h": ""})
    (tmp_path / ".github/ci").mkdir(parents=True)
    (tmp_path / BASELINE_PATH).write_text(json.dumps({"server/src/common/a.cpp": 1}))
    git(tmp_path, "add", "-A")
    git(tmp_path, "commit", "-q", "-m", "base")
    root = ["--root", str(tmp_path), "--base", "HEAD"]
    assert main(root) == 0
    (tmp_path / "server/src/common/a.cpp").write_text(
        '#include "laguna/l.h"\n#include "qwen35/q.h"\n'
    )
    (tmp_path / "server/src/qwen35").mkdir()
    (tmp_path / "server/src/qwen35/q.h").write_text("")
    (tmp_path / BASELINE_PATH).write_text(json.dumps({"server/src/common/a.cpp": 2}))
    assert main(root) == 1


def test_the_repository_is_at_its_baseline() -> None:
    assert main(["--root", str(REPO)]) == 0
