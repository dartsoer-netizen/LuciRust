"""Tests for the scope new/ of check_model_isolation.py."""

from __future__ import annotations

from pathlib import Path

import pytest
from check_model_isolation import NEW, main, scan
from scratch_repo import commit, write

BASELINE = ".github/ci/model_isolation_baseline_new.json"
ENGINE = "new/luci/inkling2/engine.h"
INCLUDE_ENGINE = "#include <luci/inkling2/engine.h>\n"
SHARED_SOURCE = "new/luci/graph/a.cpp"


@pytest.fixture(autouse=True)
def plain_output(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("GITHUB_ACTIONS", raising=False)


def tree(root: Path, files: dict[str, str]) -> None:
    write(root, {BASELINE: "{}", ENGINE: "", **files})


def run(root: Path, capsys: pytest.CaptureFixture[str], *args: str) -> tuple[int, str]:
    code = main(["--root", str(root), "--scope", "new", *args])
    return code, capsys.readouterr().out


def test_an_include_of_a_model_from_shared_code_fails(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    tree(tmp_path, {SHARED_SOURCE: INCLUDE_ENGINE})
    assert run(tmp_path, capsys) == (
        1,
        f"{SHARED_SOURCE}: reaches 1 other model(s) by #include (a new file)\n",
    )
    tree(tmp_path, {SHARED_SOURCE: ""})
    assert run(tmp_path, capsys) == (0, "model isolation: 0 reach(es) in 0 file(s), at baseline\n")


def test_the_entry_point_and_the_tests_of_a_model_may_reach_it(tmp_path: Path) -> None:
    tree(
        tmp_path,
        {
            "new/luci/c_api/luci.h": "",
            "new/luci/c_api/luci.cpp": INCLUDE_ENGINE,
            "new/luci/c_api/tests/luci.test.cpp": INCLUDE_ENGINE,
            "new/luci/inkling2/tests/engine.test.cpp": INCLUDE_ENGINE,
            "new/tests/inkling2_graphs/scenario.cpp": INCLUDE_ENGINE,
            # c_api is not followed: it reaches models on purpose.
            "new/luci/testing/a.cpp": "#include <luci/c_api/luci.h>\n",
        },
    )
    assert scan(tmp_path, NEW) == {}


def test_every_way_to_a_model_is_followed(tmp_path: Path) -> None:
    tree(
        tmp_path,
        {
            "new/luci/graph/quoted.cpp": '#include "../inkling2/engine.h"\n',
            "new/luci/graph/through.cpp": "#include <tests/gguf_writer/writer.h>\n",
            "new/tests/gguf_writer/writer.h": INCLUDE_ENGINE,
            "new/luci/other/uses.cpp": INCLUDE_ENGINE,
            "new/tests/other_graphs/uses.cpp": INCLUDE_ENGINE,
        },
    )
    assert scan(tmp_path, NEW) == {
        "new/luci/graph/quoted.cpp": ["inkling2"],
        "new/luci/graph/through.cpp": ["inkling2"],
        "new/luci/other/uses.cpp": ["inkling2"],
        "new/tests/gguf_writer/writer.h": ["inkling2"],
        "new/tests/other_graphs/uses.cpp": ["inkling2"],
    }


def test_the_scopes_do_not_see_each_other(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    server = {
        "server/CMakeLists.txt": "set(LUCE_SRC_INCLUDE_DIRS ${CMAKE_CURRENT_SOURCE_DIR}/src)\n",
        ".github/ci/model_isolation_baseline.json": "{}",
        "server/src/qwen35/q.h": "",
        "server/src/common/a.cpp": '#include "qwen35/q.h"\n',
    }
    tree(tmp_path, {**server, SHARED_SOURCE: ""})
    assert run(tmp_path, capsys)[0] == 0

    tree(tmp_path, {"server/src/common/a.cpp": "", SHARED_SOURCE: INCLUDE_ENGINE})
    assert main(["--root", str(tmp_path)]) == 0


def test_a_baseline_entry_that_is_too_high_fails(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    tree(tmp_path, {SHARED_SOURCE: ""})
    write(tmp_path, {BASELINE: f'{{"{SHARED_SOURCE}": 1}}'})
    assert run(tmp_path, capsys) == (
        1,
        f"{SHARED_SOURCE}: reaches 0 other model(s), baseline 1: "
        f"lower the baseline to 0 in {BASELINE}\n",
    )


def test_the_baseline_of_new_may_not_rise_above_its_base(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    base = commit(tmp_path, {BASELINE: "{}", ENGINE: "", SHARED_SOURCE: ""})
    write(tmp_path, {BASELINE: f'{{"{SHARED_SOURCE}": 1}}', SHARED_SOURCE: INCLUDE_ENGINE})
    assert run(tmp_path, capsys, "--base", base) == (
        1,
        f"{SHARED_SOURCE}: baseline raised from 0 to 1 and the total of new/luci/graph "
        "from 0 to 1; an entry may rise only for code moved within that directory\n",
    )
