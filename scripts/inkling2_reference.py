#!/usr/bin/env python3
"""Reference run of server/ on Inkling 2 Mini, for comparison with new/.

Runs a fixed set of prompts greedily through luce_server and writes one JSON
file per drafter mode and graph setting: prompt token ids, generated token ids,
prefill and decode speed.

The server returns no token ids, so each setting runs two server processes on
the same requests: a plain one for the speed figures, and one under gdb
(inkling2_reference_gdb.py) for the ids, the prefill path and the HIP graph
statistics. "matches_timed" says whether both produced the same text.

  python3 scripts/inkling2_reference.py --server server/build-hip-graphs/luce_server \
      --model Inkling-2-Mini-GSQ-RCO-IQ3_S.gguf --dspark drafters/dspark-luceloop/mtp.safetensors \
      --twodsd drafters/2dsd-varloop --out new/tests/reference/inkling2

The build needs -DGGML_HIP_GRAPHS=ON. Graphs "off" is the same build run with
GGML_CUDA_DISABLE_GRAPHS=1. The script refuses to start a server when hip:0
has too little free memory.
"""

from __future__ import annotations

import argparse
import contextlib
import hashlib
import json
import os
import re
import signal
import socket
import subprocess
import sys
import tempfile
import time
import urllib.request
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent
GDB_SCRIPT = Path(__file__).resolve().with_name("inkling2_reference_gdb.py")
SERVER_FLAGS = [
    "--profile", "none", "--target-device", "hip:0", "--max-ctx", "16384",
    "--no-kv-cache", "--host", "127.0.0.1",
]  # fmt: skip
# VRAM needed on top of the model and drafter files: KV, compute buffers, graphs.
HEADROOM_MIB = 2048
MODES = ("none", "dspark", "2dsd")
GRAPHS = ("on", "off")
BUILD_KEYS = (
    "CMAKE_BUILD_TYPE",
    "LUCE_GPU_BACKEND",
    "LUCE_HIP_ARCHITECTURES",
    "GGML_HIP_GRAPHS",
)

# name, sentences. Every prompt opens with its own line, so the prefix cache
# reuses at most the chat template's first tokens. The first long prompt of a
# process prefills in chunks, later long ones use the wavefront prefill.
PROMPTS = (
    ("tiny", 0),
    ("short", 3),
    ("medium", 30),
    ("long_first", 180),
    ("long_wavefront", 180),
    ("longest_wavefront", 340),
)

SUBJECTS = ("The gardener", "A librarian", "The baker", "A surveyor", "The pilot", "A potter")
ACTIONS = ("measures", "records", "sorts", "checks", "labels", "repairs", "paints")
OBJECTS = ("the clay jars", "the old maps", "the seed trays", "the oak shelves", "the glass panes")
TIMES = ("at dawn", "after lunch", "on Mondays", "before the rain", "in early spring")


def prompt_text(name: str, sentences: int) -> str:
    if not sentences:
        return "Name three colours."
    offset = sum(map(ord, name))
    body = " ".join(
        f"{SUBJECTS[(i + offset) % len(SUBJECTS)]} {ACTIONS[(3 * i + offset) % len(ACTIONS)]} "
        f"{OBJECTS[(i // 2 + offset) % len(OBJECTS)]} {TIMES[(i // 3) % len(TIMES)]}, "
        f"entry {i + 1}."
        for i in range(sentences)
    )
    return f"Notebook {name}. Summarise the entries below.\n{body}"


def server_flags(mode: str, drafter: str | None) -> list[str]:
    return [*SERVER_FLAGS, *(["--no-draft"] if mode == "none" else ["--draft", str(drafter)])]


def server_env(graphs: str) -> dict[str, str]:
    """The caller's environment without any engine switch that could change the run."""
    env = {k: v for k, v in os.environ.items() if not k.startswith(("LUCE_", "GGML_"))}
    env.pop("DEBUGINFOD_URLS", None)
    env["HIP_VISIBLE_DEVICES"] = "0"
    if graphs == "off":
        env["GGML_CUDA_DISABLE_GRAPHS"] = "1"
    return env


def parse_device(listing: str) -> dict:
    """hip:0 from `luce_server --list-devices`, without the other processes it names."""
    m = re.search(
        r"^device hip:0 arch=(\S+) type=\S+ total_mib=(\d+) free_mib=(\d+)", listing, re.MULTILINE
    )
    if not m:
        raise ValueError("no hip:0 in the device list")
    return {"device": "hip:0", "arch": m[1], "total_mib": int(m[2]), "free_mib": int(m[3])}


def parse_cache(cmake_cache: str) -> dict[str, str]:
    found = dict(re.findall(r"^(\w+):\w+=(.*)$", cmake_cache, re.MULTILINE))
    return {k: found.get(k, "") for k in BUILD_KEYS}


def graph_stats(log: str) -> dict:
    """Totals over the graph keys; each key's last GGML_CUDA_GRAPH_STATS line is cumulative."""
    last = {}
    pattern = (
        r"\[cuda-graph-stats\] key=(\S+) .*?total=(\d+) replay=(\d+) capture=(\d+) "
        r"eager=(\d+) enabled=(\d)"
    )
    for key, *values in re.findall(pattern, log):
        last[key] = [int(v) for v in values]
    sums = [sum(v[i] for v in last.values()) for i in range(4)]
    return {
        "keys": len(last),
        **dict(zip(("evaluations", "replay", "capture", "eager"), sums, strict=True)),
        "enabled_keys": sum(v[4] for v in last.values()),
    }


def parse_events(lines: list[str]) -> dict:
    """One request's gdb events."""
    events = [json.loads(line) for line in lines]
    prompts = [e["prompt"] for e in events if "prompt" in e]
    if len(prompts) != 1:
        raise ValueError(f"expected one generate call for the request, saw {len(prompts)}")
    return {
        "prompt_ids": prompts[0],
        "generated_ids": [e["token"] for e in events if "token" in e],
        "prefill_paths": sorted({e["path"] for e in events if "path" in e}),
    }


def speed(usage: dict) -> dict:
    t = usage["timings"]
    reused = t["cached_prefix_tokens"]
    return {
        "cached_prefix_tokens": reused,
        "prefill_ms": t["prefill_ms"],
        "prefill_tokens_per_sec": (usage["prompt_tokens"] - reused) / (t["prefill_ms"] / 1000.0),
        "decode_tokens_per_sec": t["decode_tokens_per_sec"],
    }


def text_hash(response: dict) -> str:
    message = response["choices"][0]["message"]
    return hashlib.sha256(json.dumps(message, sort_keys=True).encode()).hexdigest()


def differences(a: dict, b: dict) -> list[str]:
    """Names of the prompts whose prompt or generated ids differ between two result files."""
    return [
        x["name"]
        for x, y in zip(a["prompts"], b["prompts"], strict=True)
        if (x["prompt_ids"], x["generated_ids"]) != (y["prompt_ids"], y["generated_ids"])
    ]


def free_port() -> int:
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


class Server:
    """One luce_server process, optionally under gdb; only it is stopped on exit."""

    def __init__(self, args, mode: str, graphs: str, work: Path, capture: bool) -> None:
        self.port = free_port()
        self.log_path = work / "server.log"
        self.events_path = work / "events.jsonl"
        env = server_env(graphs)
        drafter = {"none": None, "dspark": args.dspark, "2dsd": args.twodsd}[mode]
        cmd = [
            str(args.server), "--model", str(args.model), *server_flags(mode, drafter),
            "--port", str(self.port),
        ]  # fmt: skip
        if capture:
            env["INKLING2_REFERENCE_EVENTS"] = str(self.events_path)
            env["GGML_CUDA_GRAPH_STATS"] = "1"
            env["GGML_CUDA_GRAPH_STATS_EVERY"] = "1"
            cmd = ["gdb", "-q", "-batch", "-nx", "-x", str(GDB_SCRIPT), "--args", *cmd]
        self.log = open(self.log_path, "w")  # noqa: SIM115 -- closed in __exit__
        self.proc = subprocess.Popen(
            cmd, env=env, stdout=self.log, stderr=subprocess.STDOUT, start_new_session=True
        )

    def __enter__(self) -> Server:
        for _ in range(900):
            if self.proc.poll() is not None:
                sys.exit(f"server exited with {self.proc.returncode}; see {self.log_path}")
            try:
                self.request("/health", None, timeout=2)
                return self
            except OSError:
                time.sleep(1)
        self.__exit__()
        sys.exit(f"server not ready after 900 s; see {self.log_path}")

    def __exit__(self, *exc: object) -> None:
        # The session holds only what this object started (gdb and the server).
        for sig in (signal.SIGTERM, signal.SIGKILL):
            for pid in session_members(self.proc.pid):
                # gdb exits by itself once the server has.
                if sig == signal.SIGKILL or pid != self.proc.pid or self.proc.args[0] != "gdb":
                    with contextlib.suppress(ProcessLookupError):
                        os.kill(pid, sig)
            try:
                self.proc.wait(timeout=90)
                break
            except subprocess.TimeoutExpired:
                continue
        self.log.close()

    def request(self, path: str, body: dict | None, timeout: float = 1800) -> dict:
        req = urllib.request.Request(
            f"http://127.0.0.1:{self.port}{path}",
            data=None if body is None else json.dumps(body).encode(),
            headers={"Content-Type": "application/json"},
        )
        with urllib.request.urlopen(req, timeout=timeout) as r:
            return json.loads(r.read() or b"{}")

    def chat(self, text: str, max_tokens: int) -> dict:
        return self.request(
            "/v1/chat/completions",
            {
                "messages": [{"role": "user", "content": text}],
                "max_tokens": max_tokens,
                "temperature": 0.0,
                "top_k": 1,
                "stream": False,
            },
        )

    def event_lines(self) -> list[str]:
        return self.events_path.read_text().splitlines() if self.events_path.exists() else []


def session_members(session: int) -> list[int]:
    pids = []
    for stat in Path("/proc").glob("[0-9]*/stat"):
        try:
            fields = stat.read_text().rsplit(")", 1)[1].split()
        except OSError:
            continue
        if int(fields[3]) == session and fields[0] != "Z":
            pids.append(int(stat.parent.name))
    return pids


def check_drafter(mode: str, log: str) -> None:
    if re.search(r"(DSpark|2DSD drafter) load failed", log):
        sys.exit(f"{mode}: the drafter did not load")


def run_timed(args, mode: str, graphs: str, work: Path) -> list[dict]:
    runs = []
    with Server(args, mode, graphs, work, capture=False) as server:
        for name, sentences in PROMPTS:
            r = server.chat(prompt_text(name, sentences), args.max_tokens)
            usage = r["usage"]
            runs.append(
                {
                    "name": name,
                    "prompt_tokens": usage["prompt_tokens"],
                    "completion_tokens": usage["completion_tokens"],
                    "spec_decode_ran": usage.get("spec_decode_ran"),
                    "text_sha256": text_hash(r),
                    **speed(usage),
                }
            )
    check_drafter(mode, server.log_path.read_text(errors="replace"))
    if mode != "none" and not any(r["spec_decode_ran"] for r in runs):
        sys.exit(f"{mode}: speculative decoding never ran; see {server.log_path}")
    if mode == "none" and any(r["spec_decode_ran"] for r in runs):
        sys.exit(f"none: a drafter ran (mtp.safetensors beside the model?); see {server.log_path}")
    return runs


def run_capture(args, mode: str, graphs: str, work: Path) -> tuple[list[dict], dict]:
    runs = []
    with Server(args, mode, graphs, work, capture=True) as server:
        for name, sentences in PROMPTS:
            seen = len(server.event_lines())
            r = server.chat(prompt_text(name, sentences), args.max_tokens)
            ids = parse_events(server.event_lines()[seen:])
            if len(ids["prompt_ids"]) != r["usage"]["prompt_tokens"]:
                sys.exit(f"{name}: captured prompt length differs from the server's count")
            runs.append({"name": name, "text_sha256": text_hash(r), **ids})
    log = server.log_path.read_text(errors="replace")
    check_drafter(mode, log)
    return runs, graph_stats(log)


def build_info(server: Path) -> dict:
    def git(*cmd: str) -> str:
        return subprocess.run(
            ["git", "-C", str(REPO), *cmd], check=True, capture_output=True, text=True
        ).stdout.strip()

    if git("status", "--porcelain", "--", "server"):
        sys.exit("server/ has uncommitted changes")
    cache = parse_cache((server.parent / "CMakeCache.txt").read_text())
    if cache["GGML_HIP_GRAPHS"] != "ON":
        sys.exit("the server was not built with GGML_HIP_GRAPHS=ON")
    return {"commit": git("rev-parse", "HEAD"), "build_flags": cache}


def check_memory(args, mode: str) -> dict:
    listing = subprocess.run(
        [str(args.server), "--list-devices"],
        env=server_env("on"),
        capture_output=True,
        text=True,
        timeout=120,
    )
    device = parse_device(listing.stdout + listing.stderr)
    files = [args.model]
    if mode == "dspark":
        files.append(args.dspark)
    elif mode == "2dsd":
        files.append(args.twodsd / "model.safetensors")
    need = sum(f.stat().st_size for f in files) // 2**20 + HEADROOM_MIB
    if device["free_mib"] < need:
        sys.exit(f"hip:0 has {device['free_mib']} MiB free, {mode} needs about {need} MiB")
    return device


def measure(args, mode: str, graphs: str, build: dict) -> dict:
    device = check_memory(args, mode)
    # Logs stay in the temporary directory: they hold local paths.
    work = Path(tempfile.mkdtemp(prefix=f"inkling2_reference.{mode}.{graphs}."))
    (work / "timed").mkdir()
    (work / "capture").mkdir()
    print(f"{mode}, graphs {graphs}: logs in {work}", flush=True)
    timed = run_timed(args, mode, graphs, work / "timed")
    captured, stats = run_capture(args, mode, graphs, work / "capture")
    prompts = []
    for t, c in zip(timed, captured, strict=True):
        matches = t.pop("text_sha256") == c.pop("text_sha256")
        prompts.append({**t, **c, "matches_timed": matches})
    drafter = {"none": None, "dspark": args.dspark, "2dsd": args.twodsd}[mode]
    return {
        **build,
        "ggml_hip_graphs": "ON",
        "ggml_cuda_disable_graphs_set": graphs == "off",
        "device": {k: device[k] for k in ("device", "arch", "total_mib")},
        "model": args.model.name,
        "mode": mode,
        "drafter": None if drafter is None else f"{drafter.parent.name}/{drafter.name}",
        "launch_flags": server_flags(mode, None if drafter is None else drafter.name),
        "max_tokens": args.max_tokens,
        "graph_stats": stats,
        "prompts": prompts,
    }


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    p.add_argument("--server", type=Path, required=True, help="luce_server binary in its build dir")
    p.add_argument("--model", type=Path, required=True, help="Inkling 2 Mini GGUF")
    p.add_argument("--dspark", type=Path, help="DSpark drafter (mtp.safetensors)")
    p.add_argument("--twodsd", type=Path, help="2DSD drafter directory")
    p.add_argument("--out", type=Path, required=True, help="directory for the result files")
    p.add_argument("--mode", choices=MODES, action="append", help="default: all")
    p.add_argument("--graphs", choices=GRAPHS, action="append", help="default: both")
    p.add_argument("--max-tokens", type=int, default=128, help="tokens per prompt (default 128)")
    p.add_argument("--suffix", default="", help="appended to result file names, e.g. .repeat")
    args = p.parse_args(argv)
    args.mode = args.mode or list(MODES)
    args.graphs = args.graphs or list(GRAPHS)
    for mode, path, flag in (
        ("dspark", args.dspark, "--dspark"),
        ("2dsd", args.twodsd, "--twodsd"),
    ):
        if mode in args.mode and path is None:
            p.error(f"mode {mode} needs {flag}")
    return args


def main() -> None:
    args = parse_args()
    args.server = args.server.resolve()
    build = build_info(args.server)
    args.out.mkdir(parents=True, exist_ok=True)
    for mode in args.mode:
        for graphs in args.graphs:
            result = measure(args, mode, graphs, build)
            path = args.out / f"{mode}.graphs-{graphs}{args.suffix}.json"
            path.write_text(json.dumps(result, indent=1) + "\n")
            print(f"wrote {path.name}")
    # Which settings give other tokens than the run without a drafter, graphs on.
    base = args.out / f"none.graphs-on{args.suffix}.json"
    if base.exists():
        reference = json.loads(base.read_text())
        for path in sorted(args.out.glob("*.json")):
            if path != base:
                diff = differences(reference, json.loads(path.read_text()))
                print(f"{path.name} vs {base.name}: {', '.join(diff) or 'same token ids'}")


if __name__ == "__main__":
    main()
