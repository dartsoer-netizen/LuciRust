"""Unit tests of inkling2_reference.py; no server or GPU.

uv run pytest -q scripts/test_inkling2_reference.py
"""

from __future__ import annotations

import json

import pytest

from scripts import inkling2_reference as ref


def test_prompts_are_deterministic_and_distinct() -> None:
    texts = [ref.prompt_text(name, n) for name, n in ref.PROMPTS]
    assert texts == [ref.prompt_text(name, n) for name, n in ref.PROMPTS]
    assert len(set(texts)) == len(texts)
    assert len({t.splitlines()[0] for t in texts}) == len(texts)


def test_server_env_drops_engine_switches(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("LUCE_INKLING2_DSPARK", "x")
    monkeypatch.setenv("GGML_CUDA_DISABLE_GRAPHS", "1")
    assert "GGML_CUDA_DISABLE_GRAPHS" not in ref.server_env("on")
    off = ref.server_env("off")
    assert off["GGML_CUDA_DISABLE_GRAPHS"] == "1"
    assert "LUCE_INKLING2_DSPARK" not in off


def test_device_listing_keeps_no_process_names() -> None:
    line = (
        "device hip:0 arch=gfx1201 type=discrete total_mib=16304 free_mib=2832 "
        "busy=pid 1 someone name=GPU\n"
    )
    assert ref.parse_device("noise\n" + line) == {
        "device": "hip:0",
        "arch": "gfx1201",
        "total_mib": 16304,
        "free_mib": 2832,
    }


def test_graph_stats_take_the_last_line_per_key() -> None:
    line = "[cuda-graph-stats] key={} n_nodes=3 total={} replay={} capture={} eager={} enabled=1\n"
    log = line.format("0xa", 1, 0, 1, 0) + line.format("0xa", 3, 2, 1, 0)
    log += line.format("0xb", 1, 0, 0, 1)
    assert ref.graph_stats(log) == {
        "keys": 2,
        "evaluations": 4,
        "replay": 2,
        "capture": 1,
        "eager": 1,
        "enabled_keys": 2,
    }


def test_events_of_one_request() -> None:
    lines = [
        json.dumps(e)
        for e in ({"prompt": [1, 2]}, {"path": "wavefront"}, {"token": 7}, {"token": 8})
    ]
    assert ref.parse_events(lines) == {
        "prompt_ids": [1, 2],
        "generated_ids": [7, 8],
        "prefill_paths": ["wavefront"],
    }
    with pytest.raises(ValueError):
        ref.parse_events(lines[1:])


def test_prefill_speed_counts_only_uncached_tokens() -> None:
    usage = {
        "prompt_tokens": 110,
        "timings": {"cached_prefix_tokens": 10, "prefill_ms": 50, "decode_tokens_per_sec": 80},
    }
    assert ref.speed(usage)["prefill_tokens_per_sec"] == 2000


def test_differences_name_the_changed_prompts() -> None:
    def result(token: int) -> dict:
        return {
            "prompts": [
                {"name": "a", "prompt_ids": [1], "generated_ids": [2]},
                {"name": "b", "prompt_ids": [1], "generated_ids": [token]},
            ]
        }

    assert ref.differences(result(2), result(2)) == []
    assert ref.differences(result(2), result(3)) == ["b"]


def test_drafter_modes_need_their_path() -> None:
    base = ["--server", "s", "--model", "m", "--out", "o"]
    assert ref.parse_args([*base, "--mode", "none"]).graphs == ["on", "off"]
    with pytest.raises(SystemExit):
        ref.parse_args([*base, "--mode", "dspark"])
