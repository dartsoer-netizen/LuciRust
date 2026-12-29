"""Tests for the scope new/ of check_env_flags.py."""

from __future__ import annotations

from pathlib import Path

import pytest
from check_env_flags import extract_new_flags, main
from scratch_repo import commit

DOC = "new/docs/environment.md"


@pytest.fixture(autouse=True)
def plain_output(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("GITHUB_STEP_SUMMARY", raising=False)


def run(
    root: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    head_files: dict[str, str],
    base_files: dict[str, str] | None = None,
    scope: str = "new",
) -> tuple[int, list[str]]:
    """Exit code and error lines of the check between two commits."""
    base = commit(root, base_files or {})
    head = commit(root, head_files)
    monkeypatch.chdir(root)
    code = main(["--base", base, "--head", head, "--scope", scope])
    return code, [line for line in capsys.readouterr().out.splitlines() if line.startswith("::")]


def error(path: str, flag: str) -> str:
    return f"::error file={path},title=Env flag {flag}::new env flag `{flag}` is not documented in `{DOC}`"


@pytest.mark.parametrize(
    ("path", "source", "flag"),
    [
        ("new/luci/graph/a.cpp", 'auto v = std::getenv("LUCI_TRACE");', "LUCI_TRACE"),
        ("new/luci/graph/a.cpp", 'auto v = secure_getenv("HOME");', "HOME"),
        ("new/luci/graph/a.cpp", "auto v = std::getenv(name);", "name"),
        ("new/app/src/a.rs", 'let v = std::env::var("LUCI_TRACE");', "LUCI_TRACE"),
        ("new/app/src/a.rs", "let v = env::var_os(VARIABLE);", "VARIABLE"),
        ("new/app/src/a.rs", "use std::env::{self, var};", "env::var"),
        ("new/app/src/a.rs", "for (k, v) in std::env::vars() {}", "env::vars"),
    ],
)
def test_a_new_variable_fails_and_without_it_passes(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    path: str,
    source: str,
    flag: str,
) -> None:
    assert run(tmp_path, monkeypatch, capsys, {path: source}) == (1, [error(path, flag)])
    assert run(tmp_path, monkeypatch, capsys, {path: "int x;"}) == (0, [])


def test_what_is_no_read_of_a_variable() -> None:
    source = """
    // std::getenv("COMMENTED")
    let a = std::env::args_os();
    let b = env!("CARGO_PKG_VERSION");
    """
    assert extract_new_flags(source) == set()


def test_a_documented_variable_passes(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    files = {
        "new/luci/graph/a.cpp": 'getenv("LUCI_A"); getenv("LUCI_B");',
        DOC: "| `LUCI_A` | off | trace |\n\n- `LUCI_B` - graph/a.cpp\n",
    }
    assert run(tmp_path, monkeypatch, capsys, files) == (0, [])


def test_a_variable_of_the_base_is_not_new(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    before = {"new/luci/graph/a.cpp": 'getenv("LUCI_A");'}
    after = {"new/app/src/a.rs": 'env::var("LUCI_A");'}
    assert run(tmp_path, monkeypatch, capsys, after, before) == (0, [])


def test_the_scopes_do_not_see_each_other(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    server = {"server/src/common/a.cpp": 'getenv("LUCE_SERVER_ONLY");'}
    assert run(tmp_path, monkeypatch, capsys, server) == (0, [])
    new = {"new/luci/graph/a.cpp": 'getenv("LUCE_NEW_ONLY");'}
    assert run(tmp_path, monkeypatch, capsys, new, scope="server") == (0, [])
