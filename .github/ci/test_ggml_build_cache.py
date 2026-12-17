from __future__ import annotations

import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import ggml_build_cache as gbc  # noqa: E402


def make_tree(root: Path, files: dict[str, str]) -> Path:
    for rel, text in files.items():
        path = root / rel
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(text, encoding="utf-8")
    return root


def test_tree_digest_ignores_mtime(tmp_path: Path) -> None:
    root = make_tree(tmp_path / "t", {"a.c": "x", "src/b.cu": "y"})
    before = gbc.tree_digest(root)
    os.utime(root / "a.c", (1, 1))
    assert gbc.tree_digest(root) == before


def test_tree_digest_sees_content_and_names(tmp_path: Path) -> None:
    base = gbc.tree_digest(make_tree(tmp_path / "a", {"a.c": "x", "b.c": "y"}))
    assert gbc.tree_digest(make_tree(tmp_path / "b", {"a.c": "x", "b.c": "z"})) != base
    assert gbc.tree_digest(make_tree(tmp_path / "c", {"a.c": "x", "c.c": "y"})) != base
    assert gbc.tree_digest(make_tree(tmp_path / "d", {"a.c": "x", "b.c": "y", "new.h": ""})) != base


def test_key_changes_with_each_part() -> None:
    base = gbc.cache_key("src", "cl /O2 a.c", ["win22-1"])
    assert base.startswith(gbc.KEY_PREFIX + "-")
    assert gbc.cache_key("src", "cl /O2 a.c", ["win22-1"]) == base
    assert gbc.cache_key("src2", "cl /O2 a.c", ["win22-1"]) != base
    assert gbc.cache_key("src", "cl /O1 a.c", ["win22-1"]) != base
    assert gbc.cache_key("src", "cl /O2 a.c", ["win22-2"]) != base


def test_commit_define_is_left_out() -> None:
    posix = 'cc -DGGML_COMMIT=\\"7745a990\\" -DGGML_VERSION=\\"0.9.11\\" -c ggml.c\ncc -O2 -c ggml-quants.c\n'
    other = posix.replace("7745a990", "46df5bf2-dirty")
    assert gbc.without_commit(posix) == gbc.without_commit(other)
    assert "7745a990" not in gbc.without_commit(posix)
    assert 'GGML_VERSION=\\"0.9.11\\"' in gbc.without_commit(posix)
    assert "cc -O2 -c ggml-quants.c" in gbc.without_commit(posix)
    msvc = 'cl.exe /DGGML_COMMIT=\\"7745a990\\" /Fo ggml.c.obj -c ggml.c'
    assert gbc.without_commit(msvc) == "cl.exe /DGGML_COMMIT=<commit> /Fo ggml.c.obj -c ggml.c"
    assert gbc.without_commit(posix.replace("-O2", "-O1")) != gbc.without_commit(posix)


def test_age_inputs_sets_every_file(tmp_path: Path) -> None:
    root = make_tree(tmp_path / "t", {"a.c": "x", "inc/deep/b.h": "y"})
    assert gbc.age_inputs([root]) == 2
    for path in (root / "a.c", root / "inc/deep/b.h"):
        assert int(path.stat().st_mtime) == gbc.OLD_MTIME
        assert path.read_text(encoding="utf-8") in ("x", "y")


def test_age_inputs_rejects_missing_directory(tmp_path: Path) -> None:
    assert gbc.main(["age-inputs", str(tmp_path / "missing")]) == 1
