#!/usr/bin/env python3
"""Stands in for the program luci with several prompts and --repeat, in
real_model_speed.test.py.

FAKE_PLAN names a JSON file: the tokens to print, how to end, the runs to leave
out, the prompt times and what the stand-in card shows while this runs.
"""

from __future__ import annotations

import json
import os
import sys
import time
from pathlib import Path

# Long enough for real_model.py to sample the card several times.
WORK_SECONDS = 0.4
FAILED_EXIT_CODE = 3


def print_runs(plan: dict, prompts: list[list[str]], repeats: int, count: int) -> None:
    print("load: 1.000 s", file=sys.stderr)
    for number, prompt in enumerate(prompts, start=1):
        for repeat in range(1, repeats + 1):
            if [number, repeat] in plan["missing_runs"]:
                continue
            label = f"prompt {number} run {repeat} "
            seconds = plan["prompt_seconds"].get(str(repeat), 1.0)
            ids = (plan["tokens"] * count)[:count]
            print(f"{label}tokens: {','.join(map(str, ids))}")
            print(
                f"{label}prompt: {len(prompt)} tokens in {seconds:.3f} s (200.0 tok/s)",
                file=sys.stderr,
            )
            print(
                f"{label}first decode step: 0.0200 s, rest: {count - 2} tokens in 0.010 s",
                file=sys.stderr,
            )


def main() -> None:
    plan = json.loads(Path(os.environ["FAKE_PLAN"]).read_text())
    pairs = list(zip(sys.argv[1::2], sys.argv[2::2], strict=True))
    arguments = dict(pairs)
    prompts = [
        Path(value).read_text().split(",") for name, value in pairs if name == "--tokens-file"
    ]
    device = Path(plan["device"])
    print(f"  Device 0: Stand-in Card, gfx0, VRAM: {plan['total_mib']} MiB", file=sys.stderr)
    (device / "gpu_busy_percent").write_text(str(plan["busy_percent"]))
    (device / "mem_info_vram_used").write_text(str(plan["used_bytes"]))
    time.sleep(WORK_SECONDS)
    (device / "gpu_busy_percent").write_text("0")
    (device / "mem_info_vram_used").write_text("0")
    if plan["end"] == "fail":
        sys.exit(FAILED_EXIT_CODE)
    print_runs(plan, prompts, int(arguments["--repeat"]), int(arguments["--n-predict"]))


if __name__ == "__main__":
    main()
