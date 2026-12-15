from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import sccache_launcher  # noqa: E402


def test_listed_source_is_uncached() -> None:
    args = ["-c", r"D:\a\x\server\deps\llama.cpp\ggml\src\ggml-cuda\mmvq.cu", "-o", "mmvq.cu.obj"]
    assert sccache_launcher.is_uncached(args)


def test_object_name_alone_does_not_match() -> None:
    assert not sccache_launcher.is_uncached(["-c", "mmq.cu", "-o", "mmvq.cu.obj"])


def test_other_sources_are_cached() -> None:
    assert not sccache_launcher.is_uncached(["-c", "src/ggml-cuda/mmvf.cu", "-o", "mmvf.cu.obj"])


def test_response_file_is_read(tmp_path: Path) -> None:
    rsp = tmp_path / "args.rsp"
    rsp.write_text('-I"C:/inc" -c "C:/src/ggml-cuda/mmvq.cu"', encoding="utf-8")
    assert sccache_launcher.is_uncached([f"@{rsp}"])


def test_routes_through_sccache(monkeypatch) -> None:
    calls: list[list[str]] = []
    monkeypatch.setattr(sccache_launcher.subprocess, "call", lambda cmd: calls.append(cmd) or 0)
    monkeypatch.setenv("SCCACHE_PATH", "sccache.exe")
    assert sccache_launcher.main(["nvcc", "-c", "a.cu"]) == 0
    assert sccache_launcher.main(["nvcc", "-c", "mmvq.cu"]) == 0
    assert calls == [["sccache.exe", "nvcc", "-c", "a.cu"], ["nvcc", "-c", "mmvq.cu"]]
