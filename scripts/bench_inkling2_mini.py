#!/usr/bin/env python3
"""Single-stream prefill and decode bench for Inkling 2 Mini, as in README.md.

Starts one luce_server process on hip:0 and sends REQUESTS greedy chat
requests whose prompts are exactly --prompt-tokens tokens long (sized with
/v1/messages/count_tokens, which tokenizes without running the model). Each
prompt opens with its own line, so the prefix cache reuses at most the chat
template's first few tokens.

The first long prompt of a process saves a prefix snapshot and prefills in
chunks; later ones use the wavefront prefill. The script reports the first
request on its own and the mean of the rest.

  python3 scripts/bench_inkling2_mini.py --server server/build-hip/luce_server \
      --model Inkling-2-Mini-GSQ-RCO-IQ3_S.gguf --prompt-tokens 16384 --graphs on

--graphs off sets GGML_CUDA_DISABLE_GRAPHS=1; on needs a build with
-DGGML_HIP_GRAPHS=ON.
"""

from __future__ import annotations

import argparse
import json
import os
import signal
import statistics
import subprocess
import sys
import tempfile
import time
import urllib.request
from pathlib import Path

# Later requests reuse the chat template's few-token prefix snapshot; any more
# reuse would mean the prefix cache skipped prefill of the prompt itself.
MAX_REUSED = 16
SERVER_FLAGS = ["--profile", "none", "--target-device", "hip:0", "--max-ctx", "65536", "--no-draft"]


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    p.add_argument("--server", required=True, help="luce_server binary")
    p.add_argument("--model", required=True, help="Inkling 2 Mini GGUF")
    p.add_argument("--prompt-tokens", type=int, required=True, help="exact prompt length in tokens")
    p.add_argument("--graphs", choices=["on", "off"], required=True, help="HIP/CUDA graph capture")
    p.add_argument("--requests", type=int, default=5, help="requests in the process (default 5)")
    p.add_argument("--output-tokens", type=int, default=64, help="tokens to generate (default 64)")
    p.add_argument("--port", type=int, default=8099)
    p.add_argument("--json", type=Path, help="write every request's numbers here")
    return p.parse_args()


class Server:
    """One luce_server process, stopped on exit from the with-block."""

    def __init__(self, args: argparse.Namespace) -> None:
        self.port = args.port
        env = dict(os.environ, HIP_VISIBLE_DEVICES="0")
        env.pop("GGML_CUDA_DISABLE_GRAPHS", None)
        if args.graphs == "off":
            env["GGML_CUDA_DISABLE_GRAPHS"] = "1"
        cmd = [args.server, "--model", args.model, *SERVER_FLAGS, "--port", str(args.port)]
        log_path = (
            Path(tempfile.gettempdir())
            / f"bench_inkling2_mini.{args.prompt_tokens}.{args.graphs}.log"
        )
        self.log = open(log_path, "w")  # noqa: SIM115 -- closed in __exit__
        self.proc = subprocess.Popen(
            cmd, env=env, stdout=self.log, stderr=subprocess.STDOUT, start_new_session=True
        )

    def __enter__(self) -> Server:
        for _ in range(900):
            if self.proc.poll() is not None:
                sys.exit(f"server exited with {self.proc.returncode}; see {self.log.name}")
            try:
                self.post("/health", None, timeout=2)
                return self
            except OSError:
                time.sleep(1)
        sys.exit("server not ready after 900 s")

    def __exit__(self, *exc: object) -> None:
        os.killpg(self.proc.pid, signal.SIGTERM)
        try:
            self.proc.wait(timeout=60)
        except subprocess.TimeoutExpired:
            os.killpg(self.proc.pid, signal.SIGKILL)
            self.proc.wait()
        self.log.close()

    def post(self, path: str, body: dict | None, timeout: float = 1800) -> dict:
        data = None if body is None else json.dumps(body).encode()
        req = urllib.request.Request(
            f"http://127.0.0.1:{self.port}{path}",
            data=data,
            headers={"Content-Type": "application/json"},
        )
        with urllib.request.urlopen(req, timeout=timeout) as r:
            return json.loads(r.read() or b"{}")

    def count(self, text: str) -> int:
        body = {"model": "luce", "messages": [{"role": "user", "content": text}]}
        return int(self.post("/v1/messages/count_tokens", body)["input_tokens"])


def words(tag: str, n: int) -> str:
    head = f"Session {tag}. Summarise the following trace.\n"
    body = " ".join(
        f"core{i % 16} writes line{i * 37 % 1009} state{'MESI'[i % 4]}" for i in range(n)
    )
    return head + body


def sized_prompt(server: Server, tag: str, target: int) -> str:
    """The longest prompt of the word stream whose count is <= target; must hit target exactly."""
    lo, hi = 0, target
    while lo < hi:
        mid = (lo + hi + 1) // 2
        if server.count(words(tag, mid)) <= target:
            lo = mid
        else:
            hi = mid - 1
    text = words(tag, lo)
    for pad in range(8):
        padded = text + " x" * pad
        if server.count(padded) == target:
            return padded
    sys.exit(f"cannot size prompt {tag} to exactly {target} tokens")


def run_one(server: Server, text: str, output_tokens: int) -> dict:
    body = {
        "messages": [{"role": "user", "content": text}],
        "max_tokens": output_tokens,
        "temperature": 0.0,
        "top_k": 1,
        "stream": False,
    }
    r = server.post("/v1/chat/completions", body)
    usage = r["usage"]
    t = usage["timings"]
    return {
        "prompt_tokens": usage["prompt_tokens"],
        "completion_tokens": usage["completion_tokens"],
        "prefill_ms": t["prefill_ms"],
        "decode_tps": t["decode_tokens_per_sec"],
        "cached_prefix_tokens": t["cached_prefix_tokens"],
        "spec_decode_ran": r.get("spec_decode_ran"),
    }


def main() -> None:
    args = parse_args()
    runs = []
    with Server(args) as server:
        prompts = [sized_prompt(server, str(k), args.prompt_tokens) for k in range(args.requests)]
        for k, text in enumerate(prompts):
            r = run_one(server, text, args.output_tokens)
            if (
                r["prompt_tokens"] != args.prompt_tokens
                or r["cached_prefix_tokens"] > MAX_REUSED
                or r["spec_decode_ran"]
            ):
                sys.exit(f"request {k} is not a clean measurement: {r}")
            r["prefill_tps"] = r["prompt_tokens"] / (r["prefill_ms"] / 1000.0)
            runs.append(r)
            print(
                f"request {k}: prefill {r['prefill_tps']:.0f} tok/s, decode {r['decode_tps']:.1f} tok/s",
                flush=True,
            )
    later = runs[1:]
    summary = {
        "prompt_tokens": args.prompt_tokens,
        "graphs": args.graphs,
        "prefill_first_tps": runs[0]["prefill_tps"],
        "prefill_later_tps": statistics.mean(r["prefill_tps"] for r in later) if later else None,
        "decode_tps": statistics.mean(r["decode_tps"] for r in runs),
    }
    print(json.dumps(summary))
    if args.json:
        args.json.write_text(json.dumps({"summary": summary, "runs": runs}, indent=1))


if __name__ == "__main__":
    main()
