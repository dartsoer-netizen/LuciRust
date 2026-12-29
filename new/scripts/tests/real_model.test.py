#!/usr/bin/env python3
"""That new/scripts/real_model.py turns red, with a stand-in luci, sysfs and proc.

Runs on the CPU and needs the standard library only.
"""

from __future__ import annotations

import json
import os
import shutil
import signal
import subprocess
import sys
import tempfile
import time
import unittest
from pathlib import Path

TESTS = Path(__file__).resolve().parent
SCRIPT = TESTS.parent / "real_model.py"

TOTAL_MIB = 100
BYTES_PER_MIB = 1024 * 1024
MODEL_BYTES = 8 * BYTES_PER_MIB
# What the stand-in card shows while the stand-in luci runs.
BUSY_PERCENT = 90
USED_BYTES = 40 * BYTES_PER_MIB
SAVED_TOKENS = (11, 12, 13)
SCRIPT_TIMEOUT_SECONDS = 60
# For the run that hangs.
LUCI_TIMEOUT_SECONDS = 1
POLL_SECONDS = 0.05


class RealModelScript(unittest.TestCase):
    def setUp(self) -> None:
        self.work = Path(tempfile.mkdtemp(prefix="luci-real-test."))
        self.addCleanup(shutil.rmtree, self.work)
        build = self.work / "build"
        build.mkdir()
        (build / "CMakeCache.txt").write_text("GGML_HIP_GRAPHS:BOOL=ON\n")
        self.luci = build / "luci"
        shutil.copy(TESTS / "fake_luci.py", self.luci)
        self.luci.chmod(0o755)
        self.model = self.work / "model.gguf"
        with self.model.open("wb") as file:
            file.truncate(MODEL_BYTES)
        self.device = self.work / "sys" / "class" / "drm" / "card0" / "device"
        self.device.mkdir(parents=True)
        (self.device / "mem_info_vram_total").write_text(str(TOTAL_MIB * BYTES_PER_MIB))
        (self.device / "gpu_busy_percent").write_text("0")
        (self.device / "mem_info_vram_used").write_text("0")
        self.proc = self.work / "proc"
        self.proc.mkdir()
        self.pid_file = self.work / "pid"
        self.saved = {
            "mode": "none",
            "drafter": None,
            "model": self.model.name,
            "launch_flags": ["--max-ctx", "16384", "--no-draft"],
            "ggml_hip_graphs": "ON",
            "ggml_cuda_disable_graphs_set": False,
            "prompts": [{
                "name": "tiny",
                "prompt_ids": [1, 2],
                "generated_ids": list(SAVED_TOKENS),
                "prefill_tokens_per_sec": 100.0,
                "decode_tokens_per_sec": 100.0,
                "prefill_paths": [],
            }],
        }
        self.plan = {
            "device": str(self.device),
            "pid_file": str(self.pid_file),
            "total_mib": TOTAL_MIB,
            "busy_percent": BUSY_PERCENT,
            "used_bytes": USED_BYTES,
            "tokens": list(SAVED_TOKENS),
            "end": "exit",
        }

    def command(self, *extra: str) -> tuple[list[str], dict[str, str]]:
        reference = self.work / "reference.json"
        reference.write_text(json.dumps(self.saved))
        plan = self.work / "plan.json"
        plan.write_text(json.dumps(self.plan))
        command = [
            sys.executable, str(SCRIPT), "--luci", str(self.luci), "--model", str(self.model),
            "--graphs", "on", "--reference", str(reference),
            "--sysfs-root", str(self.work / "sys"), "--proc-root", str(self.proc), *extra,
        ]
        return command, {**os.environ, "FAKE_PLAN": str(plan)}

    def run_script(self, *extra: str) -> subprocess.CompletedProcess[str]:
        command, env = self.command(*extra)
        return subprocess.run(
            command, env=env, capture_output=True, text=True, timeout=SCRIPT_TIMEOUT_SECONDS
        )

    def assert_red(self, reason: str, *extra: str) -> str:
        result = self.run_script(*extra)
        last = result.stdout.splitlines()[-1]
        print(f"{self.id().rsplit('.', 1)[1]}: exit {result.returncode}: {last}", file=sys.stderr)
        self.assertEqual(result.returncode, 1, result.stdout + result.stderr)
        self.assertTrue(last.startswith("REAL MODEL FAILED: "), last)
        self.assertIn(reason, last)
        return result.stdout

    def assert_process_gone(self) -> None:
        with self.assertRaises(ProcessLookupError):
            os.kill(int(self.pid_file.read_text()), 0)

    def test_equal_tokens(self) -> None:
        numbers = self.work / "numbers.json"
        result = self.run_script("--json", str(numbers), "--prompt-tokens", "5")
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
        last = result.stdout.splitlines()[-1]
        # One saved prompt with three tokens; the long prompt is not compared.
        self.assertTrue(last.startswith("NO DIFFERENCE FOUND in 1 prompts, 3 tokens. NOT CHECKED:"))
        # 200 and 50 tok/s of the stand-in beside 100 of the saved run.
        self.assertIn("prefill 200.0 tok/s (saved 100.0, +100.0%)", result.stdout)
        self.assertIn("decode 50.0 tok/s (saved 100.0, -50.0%)", result.stdout)
        self.assertIn("Stand-in Card: load 90 %, memory 40 MiB (+40)", result.stdout)
        report = json.loads(numbers.read_text())
        self.assertEqual([p["name"] for p in report["prompts"]], ["tiny", "long"])
        self.assertEqual(report["prompts"][1]["prompt_tokens"], 5)

    def test_wrong_token(self) -> None:
        self.plan["tokens"] = [11, 99, 13]
        out = self.assert_red("tiny at position 1 (from 0): saved 12, luci 99")
        self.assertIn("last lines of the log of luci:\n  Device 0: Stand-in Card", out)

    def test_too_few_tokens(self) -> None:
        self.plan["tokens"] = [11, 12]
        self.assert_red("luci printed 2 tokens, asked for 3")

    def test_empty_output(self) -> None:
        self.plan["tokens"] = []
        self.assert_red("luci printed 0 tokens, asked for 3")

    def test_abort(self) -> None:
        self.plan["end"] = "abort"
        self.assert_red("luci died from SIGABRT")

    def test_hang(self) -> None:
        self.plan["end"] = "hang"
        self.assert_red("luci hangs", "--timeout", str(LUCI_TIMEOUT_SECONDS))
        self.assert_process_gone()

    def test_no_load(self) -> None:
        self.plan["busy_percent"] = 0
        self.assert_red("no card worked")

    def test_no_memory(self) -> None:
        self.plan["used_bytes"] = 0
        self.assert_red("no card worked")

    def test_no_card(self) -> None:
        self.plan["total_mib"] = TOTAL_MIB + 1
        self.assert_red("no card")

    def test_settings_mismatch(self) -> None:
        self.assert_red("chunk size is 1024 there, 512 here", "--chunk", "512")
        self.assertFalse(self.pid_file.exists(), "luci must not run")

    def test_unknown_flag_of_the_saved_run(self) -> None:
        self.saved["launch_flags"] += ["--ubatch-size", "512"]
        self.assert_red("it has the flag --ubatch-size")

    def test_nothing_to_compare(self) -> None:
        self.saved["prompts"][0]["prefill_paths"] = ["wavefront"]
        self.assert_red("no prompt was compared")

    def test_card_in_use(self) -> None:
        other = self.proc / "4242"
        other.mkdir()
        (other / "comm").write_text("llama-server\n")
        self.assert_red("the card is in use by llama-server (pid 4242)")
        self.assertFalse(self.pid_file.exists(), "luci must not run")

    def test_interrupted(self) -> None:
        self.plan["end"] = "hang"
        command, env = self.command()
        with subprocess.Popen(command, env=env, stdout=subprocess.PIPE, text=True) as script:
            deadline = time.monotonic() + SCRIPT_TIMEOUT_SECONDS
            while not (self.pid_file.exists() and self.pid_file.read_text()):
                self.assertLess(time.monotonic(), deadline, "the stand-in did not start")
                time.sleep(POLL_SECONDS)
            script.send_signal(signal.SIGTERM)
            out, _ = script.communicate(timeout=SCRIPT_TIMEOUT_SECONDS)
        self.assertEqual(script.returncode, 1, out)
        self.assertEqual(out.splitlines()[-1], "REAL MODEL FAILED: interrupted by SIGTERM")
        self.assert_process_gone()


if __name__ == "__main__":
    unittest.main()
