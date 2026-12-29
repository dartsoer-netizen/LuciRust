#!/usr/bin/env python3
"""The mode 'speed' of new/scripts/real_model.py, with a stand-in luci, sysfs and proc.

The stand-in card, the saved run and the checks are those of real_model.test.py.
Runs on the CPU and needs the standard library only.
"""

from __future__ import annotations

import importlib.util
import json
import shutil
import unittest
from pathlib import Path

TESTS = Path(__file__).resolve().parent
spec = importlib.util.spec_from_file_location("real_model_test", TESTS / "real_model.test.py")
shared = importlib.util.module_from_spec(spec)
spec.loader.exec_module(shared)

LENGTHS = "2,5"
OUTPUT_TOKENS = 3
SLOW_PROMPT_SECONDS = 2.0
# Among the prompts luci gets, counted from 1: the warm-up, 2 tokens, 5 tokens.
PROMPT_OF_FIVE = 3
REPEATS = (1, 2, 3)


class Speed(unittest.TestCase):
    # Borrowed, not inherited: a subclass would run the other cases again.
    run_script = shared.RealModelScript.run_script
    assert_red = shared.RealModelScript.assert_red

    def setUp(self) -> None:
        shared.RealModelScript.setUp(self)
        shutil.copy(TESTS / "fake_luci_speed.py", self.luci)
        self.plan["missing_runs"] = []
        self.plan["prompt_seconds"] = {}
        self.numbers = self.work / "numbers.json"

    def command(self, *extra: str) -> tuple[list[str], dict[str, str]]:
        command, env = shared.RealModelScript.command(
            self, "--lengths", LENGTHS, "--output-tokens", str(OUTPUT_TOKENS),
            "--json", str(self.numbers), *extra,
        )
        # The mode is the first argument after the script.
        command.insert(command.index(str(shared.SCRIPT)) + 1, "speed")
        return command, env

    def test_speed(self) -> None:
        self.plan["prompt_seconds"] = {"2": SLOW_PROMPT_SECONDS}
        result = self.run_script()
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
        rows = [line.split() for line in result.stdout.splitlines()]
        self.assertEqual(rows[-1], "SPEED MEASURED: 2 lengths, 3 repeats, graphs on".split())
        # The second repeat takes 2 s beside a median of 1 s. The first step is
        # 0.02 s and the one later token 0.01 s.
        self.assertIn(["2", "2", "2.000*", "200.0", "20.0", "10.00"], rows)
        # The saved prompt of 2 tokens has 100 tok/s, so 10 ms for a token.
        self.assertIn(["2", "median", "1.000", "200.0", "20.0", "10.00", "saved:", "prompt",
                       "100.0", "tok/s,", "10.00", "ms/token"], rows)
        self.assertIn("warm-up, not measured: 1024 tokens, prompt 1.000 2.000 1.000 s",
                      result.stdout)
        self.assertIn("load 1.0 s", result.stdout)
        self.assertIn("Stand-in Card: load 90 %, memory 40 MiB (+40)", result.stdout)
        report = json.loads(self.numbers.read_text())
        self.assertEqual([x["prompt_tokens"] for x in report["lengths"]], [2, 5])
        self.assertEqual(len(report["lengths"][1]["repeats"]), len(REPEATS))
        self.assertEqual(report["load"]["memory_mib"],
                         shared.USED_BYTES // shared.BYTES_PER_MIB)
        self.assertIsNone(report["lengths"][1]["saved_speed"])

    def test_missing_repeat(self) -> None:
        self.plan["missing_runs"] = [[PROMPT_OF_FIVE, 2]]
        self.assert_red("luci printed no run 2 of the prompt of 5 tokens")

    def test_missing_prompt(self) -> None:
        self.plan["missing_runs"] = [[PROMPT_OF_FIVE, repeat] for repeat in REPEATS]
        self.assert_red("luci printed no run of the prompt of 5 tokens")

    def test_failed_luci(self) -> None:
        self.plan["end"] = "fail"
        self.assert_red("luci failed with exit code 3")


if __name__ == "__main__":
    unittest.main()
