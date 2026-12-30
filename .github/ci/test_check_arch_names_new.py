"""Tests for the scope new/ of check_arch_names.py."""

from __future__ import annotations

from pathlib import Path

import pytest
from check_arch_names import main
from scratch_repo import commit, write

BASELINE = ".github/ci/arch_names_baseline_new.json"


@pytest.fixture(autouse=True)
def plain_output(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("GITHUB_ACTIONS", raising=False)


def run(root: Path, capsys: pytest.CaptureFixture[str], *args: str) -> tuple[int, str]:
    code = main(["--root", str(root), "--scope", "new", *args])
    return code, capsys.readouterr().out


@pytest.mark.parametrize("folder", ["graph", "testing"])
def test_a_name_in_a_shared_folder_of_new_fails(
    tmp_path: Path, capsys: pytest.CaptureFixture[str], folder: str
) -> None:
    source = f"new/luci/{folder}/a.cpp"
    write(tmp_path, {BASELINE: "{}", source: "int inkling_width;\n"})
    assert run(tmp_path, capsys) == (1, f"{source}: 1 architecture name(s) (a new file)\n")
    write(tmp_path, {source: "int width;\n"})
    assert run(tmp_path, capsys) == (0, "architecture names: 0 in 0 file(s), at baseline\n")


def test_the_scopes_do_not_see_each_other(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    server_baseline = ".github/ci/arch_names_baseline.json"
    write(tmp_path, {BASELINE: "{}", server_baseline: "{}"})
    write(tmp_path, {"server/src/common/a.cpp": "int inkling_width;\n"})
    # A model names itself: only graph/ and testing/ are read.
    write(tmp_path, {"new/luci/inkling2/a.cpp": "int inkling_width;\n"})
    assert run(tmp_path, capsys)[0] == 0

    write(tmp_path, {"server/src/common/a.cpp": "", "new/luci/graph/a.cpp": "int ds4_width;\n"})
    assert main(["--root", str(tmp_path)]) == 0


def test_a_baseline_entry_that_is_too_high_fails(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    write(tmp_path, {BASELINE: '{"new/luci/graph/a.cpp": 1}', "new/luci/graph/a.cpp": "int x;\n"})
    assert run(tmp_path, capsys) == (
        1,
        "new/luci/graph/a.cpp: 0 architecture name(s), baseline 1: "
        f"lower the baseline to 0 in {BASELINE}\n",
    )


def test_the_baseline_of_new_may_not_rise_above_its_base(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    base = commit(tmp_path, {BASELINE: "{}", "new/luci/graph/a.cpp": "int x;\n"})
    write(
        tmp_path,
        {BASELINE: '{"new/luci/graph/a.cpp": 1}', "new/luci/graph/a.cpp": "int ds4_x;\n"},
    )
    assert run(tmp_path, capsys, "--base", base) == (
        1,
        "new/luci/graph/a.cpp: baseline raised from 0 to 1 and the total of new/luci/graph "
        "from 0 to 1; an entry may rise only for code moved within that directory\n",
    )
