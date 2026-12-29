#!/usr/bin/env python3
"""Stands in for the program luci in real_model.test.py.

FAKE_PLAN names a JSON file: the tokens to print, how to end, and what the
stand-in card shows while this runs.
"""

from __future__ import annotations

import ctypes
import json
import os
import signal
import sys
import time
from pathlib import Path

# Long enough for real_model.py to sample the card several times.
WORK_SECONDS = 0.4
HANG_SECONDS = 60.0


def main() -> None:
    plan = json.loads(Path(os.environ["FAKE_PLAN"]).read_text())
    arguments = dict(zip(sys.argv[1::2], sys.argv[2::2], strict=True))
    prompt = Path(arguments["--tokens-file"]).read_text().split(",")
    device = Path(plan["device"])
    Path(plan["pid_file"]).write_text(str(os.getpid()))
    print(f"  Device 0: Stand-in Card, gfx0, VRAM: {plan['total_mib']} MiB", file=sys.stderr)
    (device / "gpu_busy_percent").write_text(str(plan["busy_percent"]))
    (device / "mem_info_vram_used").write_text(str(plan["used_bytes"]))
    time.sleep(HANG_SECONDS if plan["end"] == "hang" else WORK_SECONDS)
    (device / "gpu_busy_percent").write_text("0")
    (device / "mem_info_vram_used").write_text("0")
    if plan["end"] == "abort":
        # Not dumpable: the kernel starts no core dump handler, so no crash report.
        pr_set_dumpable = 4  # PR_SET_DUMPABLE of <linux/prctl.h>
        ctypes.CDLL(None).prctl(pr_set_dumpable, 0)
        os.kill(os.getpid(), signal.SIGABRT)
    print(",".join(map(str, plan["tokens"])))
    print(f"prompt: {len(prompt)} tokens in 1.000 s (200.0 tok/s)", file=sys.stderr)
    print("decode: 2 tokens in 1.000 s (50.0 tok/s)", file=sys.stderr)


if __name__ == "__main__":
    main()
