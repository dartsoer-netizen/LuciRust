#!/usr/bin/env python3
"""Runs the program luci on a real model on the GPU (task 10b of new/docs/status.md).

Compares its tokens with the saved ones of the old engine (no drafter), prints
prefill and decode speed beside the saved ones, and requires that sysfs shows
the card working while luci runs. A difference in speed is reported, not judged.

With 'speed' as the first argument it compares no tokens: it times prompts of
several lengths, each repeated, in one process of luci, after a warm-up prompt.

    new/scripts/real_model.py --model model.gguf --graphs on [--prompt-tokens 16384]
    new/scripts/real_model.py speed --model model.gguf [--graphs off]

The last line is 'REAL MODEL FAILED: <reason>' (exit code not 0),
'NO DIFFERENCE FOUND in ... NOT CHECKED: ...' or 'SPEED MEASURED: ...'.

What can fail returns a Failure. The one exception raised here is Interrupted:
a signal handler has no other way to stop what runs.
"""

from __future__ import annotations

import argparse
import dataclasses
import enum
import json
import os
import re
import signal
import statistics
import subprocess
import sys
import tempfile
import time
from pathlib import Path

NEW = Path(__file__).resolve().parents[1]
DEFAULT_PROGRAM = NEW / "build-hip" / "app" / "target" / "debug" / "luci"
REFERENCE_DIR = NEW / "tests" / "reference" / "inkling2"

# The chunk of the old engine when no flag names one (status.md, row generation).
OLD_CHUNK_TOKENS = 1024
# The context of the saved runs.
DEFAULT_CTX_TOKENS = 16384
# From this many chunks on the old engine runs the wavefront prefill (task 12).
WAVEFRONT_CHUNKS = 2
# The flags of luce_server in a saved run that are known not to change the chunk.
FLAGS_WITH_VALUE = ("--profile", "--target-device", "--max-ctx", "--host")
FLAGS_WITHOUT_VALUE = ("--no-kv-cache", "--no-draft")
# Processes that hold the card. ROCm users are also found through kfd.
CARD_PROGRAMS = ("llama-server", "luce_server", "luci")
# Drawing a desktop stays below this, running a model does not.
MIN_BUSY_PERCENT = 20
# The card must take at least this part of the model file: 1/2 of it.
MODEL_SHARE_DIVISOR = 2
SAMPLE_INTERVAL_SECONDS = 0.05
DEFAULT_TIMEOUT_SECONDS = 900.0
LOG_TAIL_LINES = 15
BYTES_PER_MIB = 1024 * 1024
MICROWATTS_PER_WATT = 1_000_000
MS_PER_SECOND = 1000.0
DEFAULT_LENGTHS = "69,502,1024,2048"
DEFAULT_REPEATS = 3
DEFAULT_OUTPUT_TOKENS = 65
# One token comes with the prompt, one is the first decode step, one is a later one.
MIN_OUTPUT_TOKENS = 3
# A repeat above this many times the median is marked.
OUTLIER_FACTOR = 1.5

DEVICE_LINE = re.compile(r"^\s*Device \d+: ([^,]+),.*VRAM: (\d+) MiB", re.MULTILINE)


class Mode(enum.Enum):
    TOKENS = "tokens"
    SPEED = "speed"


class Graphs(enum.Enum):
    ON = "on"
    OFF = "off"


@dataclasses.dataclass(frozen=True)
class Failure:
    """Why the run is red."""

    reason: str


class Interrupted(BaseException):
    """A signal asked the script to end."""


@dataclasses.dataclass(frozen=True)
class Speed:
    prefill: float
    decode: float


@dataclasses.dataclass(frozen=True)
class Load:
    """What one card showed while luci ran."""

    busy_percent: int
    memory_mib: int
    memory_rise_mib: int
    power_watts: float | None

    def __str__(self) -> str:
        power = "unknown" if self.power_watts is None else f"{self.power_watts:.0f} W"
        return (
            f"load {self.busy_percent} %, memory {self.memory_mib} MiB "
            f"(+{self.memory_rise_mib}), power {power}"
        )


@dataclasses.dataclass(frozen=True)
class Reading:
    busy_percent: int
    vram_bytes: int
    power_microwatts: int | None


class Card:
    """One GPU in sysfs."""

    def __init__(self, device: Path) -> None:
        self._device = device

    @staticmethod
    def find_all(sysfs: Path) -> list[Card]:
        devices = sorted(sysfs.glob("class/drm/card*/device"))
        return [Card(d) for d in devices if (d / "gpu_busy_percent").exists()]

    def total_mib(self) -> int | None:
        total = self._number("mem_info_vram_total")
        return None if total is None else total // BYTES_PER_MIB

    def read(self) -> Reading | None:
        busy = self._number("gpu_busy_percent")
        used = self._number("mem_info_vram_used")
        if busy is None or used is None:
            return None
        return Reading(busy, used, self._power())

    def _power(self) -> int | None:
        for name in ("power1_average", "power1_input"):
            for path in self._device.glob(f"hwmon/hwmon*/{name}"):
                return self._number(str(path.relative_to(self._device)))
        return None

    def _number(self, name: str) -> int | None:
        try:
            return int((self._device / name).read_text())
        except (OSError, ValueError):
            return None


class Sampler:
    """The readings of every card during one run of luci."""

    def __init__(self, cards: list[Card]) -> None:
        self._readings: list[tuple[Card, list[Reading]]] = [(card, []) for card in cards]

    def sample(self) -> None:
        for card, readings in self._readings:
            reading = card.read()
            if reading is not None:
                readings.append(reading)

    def load(self, total_mib: int) -> Load | Failure:
        """Of the card with this much memory."""
        for card, readings in self._readings:
            if card.total_mib() == total_mib and readings:
                powers = [r.power_microwatts for r in readings if r.power_microwatts is not None]
                peak = max(r.vram_bytes for r in readings)
                return Load(
                    max(r.busy_percent for r in readings),
                    peak // BYTES_PER_MIB,
                    (peak - min(r.vram_bytes for r in readings)) // BYTES_PER_MIB,
                    max(powers) / MICROWATTS_PER_WATT if powers else None,
                )
        return Failure(f"no card: sysfs has no card with {total_mib} MiB of memory")


@dataclasses.dataclass(frozen=True)
class Run:
    """What one run of luci printed and what the card showed."""

    tokens: list[int]
    speed: Speed
    card_name: str
    load: Load
    log_tail: str


@dataclasses.dataclass(frozen=True)
class Output:
    """What one process of luci printed and the readings of the cards meanwhile."""

    text: str
    log: str
    sampler: Sampler

    def log_tail(self) -> str:
        return "\n".join(self.log.splitlines()[-LOG_TAIL_LINES:])

    def print_log_tail(self) -> None:
        print(f"last lines of the log of luci:\n{self.log_tail()}", flush=True)


class Luci:
    """The program, its model and the settings of every run."""

    def __init__(self, args: argparse.Namespace, model_bytes: int, cards: list[Card]) -> None:
        self._program: Path = args.luci
        self._model: Path = args.model
        self._chunk: int = args.chunk
        self._timeout: float = args.timeout
        self._env = self._environment(Graphs(args.graphs))
        self._model_bytes = model_bytes
        self._cards = cards

    @staticmethod
    def open(args: argparse.Namespace) -> Luci | Failure:
        try:
            model_bytes = args.model.stat().st_size
        except OSError as error:
            return Failure(f"cannot read the model: {error}")
        cards = Card.find_all(args.sysfs_root)
        if not cards:
            return Failure(f"no card under {args.sysfs_root}")
        return Luci(args, model_bytes, cards)

    @staticmethod
    def _environment(graphs: Graphs) -> dict[str, str]:
        """Without any engine switch of the caller that could change the run."""
        env = {
            k: v for k, v in os.environ.items() if not k.startswith(("GGML_", "LUCE_", "LUCI_"))
        }
        env.setdefault("HIP_VISIBLE_DEVICES", "0")
        if graphs is Graphs.OFF:
            env["GGML_CUDA_DISABLE_GRAPHS"] = "1"
        return env

    def run(self, prompt: list[int], count: int, ctx: int) -> Run | Failure:
        """One prompt, one run: the tokens and the speed of luci."""
        output = self.execute([prompt], count, ctx)
        if isinstance(output, Failure):
            return output
        run = self._parse(output, count)
        if isinstance(run, Failure):
            output.print_log_tail()
        return run

    def execute(
        self, prompts: list[list[int]], count: int, ctx: int, extra: tuple[str, ...] = ()
    ) -> Output | Failure:
        """One process of luci on all the prompts, in their order. What it
        returns ended with exit code 0; see card() for the rest."""
        with tempfile.TemporaryDirectory(prefix="luci-real-") as work:
            command = [str(self._program), "--model", str(self._model)]
            for index, prompt in enumerate(prompts):
                ids = Path(work) / f"prompt{index}"
                ids.write_text(",".join(map(str, prompt)))
                command += ["--tokens-file", str(ids)]
            command += [
                *("--n-predict", str(count), "--max-ctx", str(ctx)),
                *("--max-chunk", str(self._chunk), "--device", "gpu"),
                *extra,
            ]
            with open(Path(work) / "out", "w+b") as out, open(Path(work) / "err", "w+b") as err:
                sampler = Sampler(self._cards)
                code = self._watch(command, out, err, sampler)
                out.seek(0)
                err.seek(0)
                log = err.read().decode(errors="replace")
                text = out.read().decode(errors="replace")
        output = Output(text, log, sampler)
        failure = code if isinstance(code, Failure) else self._ending(code)
        if failure:
            output.print_log_tail()
            return failure
        return output

    def _watch(self, command: list[str], out, err, sampler: Sampler) -> int | Failure:
        """The exit code of luci."""
        sampler.sample()
        process = None
        try:
            try:
                process = subprocess.Popen(
                    command, stdout=out, stderr=err, env=self._env, start_new_session=True
                )
            except OSError as error:
                return Failure(f"cannot start luci: {error}")
            deadline = time.monotonic() + self._timeout
            while process.poll() is None:
                if time.monotonic() > deadline:
                    return Failure(f"luci hangs: not done after {self._timeout:g} s")
                sampler.sample()
                time.sleep(SAMPLE_INTERVAL_SECONDS)
            return process.returncode
        finally:
            # Also when the script is interrupted: nothing of the run stays.
            if process is not None and process.poll() is None:
                os.killpg(process.pid, signal.SIGKILL)
                process.wait()

    @staticmethod
    def _ending(code: int) -> Failure | None:
        if code < 0:
            return Failure(f"luci died from {signal.Signals(-code).name}")
        if code != 0:
            return Failure(f"luci failed with exit code {code}")
        return None

    def card(self, output: Output) -> tuple[str, Load] | Failure:
        """The card that luci named and what it showed, if it ran the model."""
        device = DEVICE_LINE.search(output.log)
        if device is None:
            return Failure("no card: luci named none")
        name, load = device.group(1).strip(), output.sampler.load(int(device.group(2)))
        if isinstance(load, Failure):
            return load
        return self._idle(name, load) or (name, load)

    def _parse(self, output: Output, count: int) -> Run | Failure:
        try:
            tokens = [int(word) for word in output.text.strip().split(",") if word]
        except ValueError as error:
            return Failure(f"luci printed something that is no token id: {error}")
        if len(tokens) != count:
            return Failure(f"luci printed {len(tokens)} tokens, asked for {count}")
        prefill = self._speed(output.log, "prompt")
        decode = self._speed(output.log, "decode")
        if prefill is None or decode is None:
            return Failure("luci printed no speed")
        card = self.card(output)
        if isinstance(card, Failure):
            return card
        name, load = card
        return Run(tokens, Speed(prefill, decode), name, load, output.log_tail())

    def _idle(self, name: str, load: Load) -> Failure | None:
        """Why the readings do not show that the card ran the model."""
        if load.busy_percent < MIN_BUSY_PERCENT:
            return Failure(f"no card worked: the load of {name} stayed at {load.busy_percent} %")
        needed_mib = self._model_bytes // MODEL_SHARE_DIVISOR // BYTES_PER_MIB
        if load.memory_rise_mib < needed_mib:
            return Failure(
                f"no card worked: the memory of {name} rose by {load.memory_rise_mib} MiB, "
                f"the model needs at least {needed_mib}"
            )
        return None

    @staticmethod
    def _speed(log: str, stage: str) -> float | None:
        found = re.search(rf"^{stage}: .*\(([0-9.]+) tok/s\)$", log, re.MULTILINE)
        return None if found is None else float(found.group(1))


class Reference:
    """The saved run of the old engine."""

    def __init__(self, saved: dict) -> None:
        self._saved = saved

    @staticmethod
    def open(path: Path) -> Reference | Failure:
        try:
            return Reference(json.loads(path.read_text()))
        except (OSError, ValueError) as error:
            return Failure(f"cannot read the saved run {path}: {error}")

    def mismatch(self, args: argparse.Namespace) -> Failure | None:
        """Why a comparison would not be fair."""
        saved = self._saved
        flags = self._flags(saved["launch_flags"])
        if isinstance(flags, Failure):
            return flags
        checks = (
            ("drafter", (saved["mode"], saved["drafter"], "--no-draft" in flags),
             ("none", None, True)),
            ("model file", saved["model"], args.model.name),
            ("context size", flags.get("--max-ctx"), str(args.ctx)),
            ("chunk size", OLD_CHUNK_TOKENS, args.chunk),
            ("GGML_HIP_GRAPHS", saved["ggml_hip_graphs"], "ON"),
            ("graphs disabled", saved["ggml_cuda_disable_graphs_set"],
             Graphs(args.graphs) is Graphs.OFF),
        )
        for setting, theirs, ours in checks:
            if theirs != ours:
                return Failure(
                    f"not comparable with the saved run: {setting} is {theirs} there, {ours} here"
                )
        return None

    @staticmethod
    def _flags(words: list[str]) -> dict[str, str] | Failure:
        flags: dict[str, str] = {}
        rest = iter(words)
        for word in rest:
            if word in FLAGS_WITH_VALUE:
                flags[word] = next(rest, "")
            elif word in FLAGS_WITHOUT_VALUE:
                flags[word] = ""
            else:
                return Failure(
                    f"not comparable with the saved run: it has the flag {word}, "
                    "which may change how a prompt is cut"
                )
        return flags

    def prompts(self) -> list[dict]:
        return self._saved["prompts"]


@dataclasses.dataclass(frozen=True)
class Timing:
    """The times of one repeat of one prompt."""

    prompt_seconds: float
    prompt_tokens_per_second: float
    first_step_ms: float
    later_token_ms: float


class SpeedLines:
    """The lines that luci prints for each of several runs."""

    TOKENS = re.compile(r"^prompt (\d+) run (\d+) tokens: ([\d,]+)$", re.MULTILINE)
    PROMPT = re.compile(
        r"^prompt (\d+) run (\d+) prompt: (\d+) tokens in ([\d.]+) s \(([\d.]+) tok/s\)$",
        re.MULTILINE,
    )
    DECODE = re.compile(
        r"^prompt (\d+) run (\d+) first decode step: ([\d.]+) s, "
        r"rest: (\d+) tokens in ([\d.]+) s",
        re.MULTILINE,
    )
    LOAD = re.compile(r"^load: ([\d.]+) s$", re.MULTILINE)

    def __init__(self, output: Output, output_tokens: int, repeats: int) -> None:
        self._tokens = self._by_run(self.TOKENS, output.text)
        self._prompt = self._by_run(self.PROMPT, output.log)
        self._decode = self._by_run(self.DECODE, output.log)
        load = self.LOAD.search(output.log)
        self._load_seconds = None if load is None else float(load.group(1))
        self._output_tokens = output_tokens
        self._repeats = repeats

    @staticmethod
    def _by_run(pattern: re.Pattern[str], text: str) -> dict[tuple[int, int], tuple[str, ...]]:
        return {(int(m[1]), int(m[2])): m.groups()[2:] for m in pattern.finditer(text)}

    def load_seconds(self) -> float | Failure:
        if self._load_seconds is None:
            return Failure("luci printed no load time")
        return self._load_seconds

    def repeats_of(self, number: int, length: int) -> list[Timing] | Failure:
        """Every repeat of the prompt `number`, counted from 1 as luci does."""
        keys = [(number, repeat) for repeat in range(1, self._repeats + 1)]
        parts = (self._tokens, self._prompt, self._decode)
        missing = [repeat for p, repeat in keys if any((p, repeat) not in x for x in parts)]
        if len(missing) == self._repeats:
            return Failure(f"luci printed no run of the prompt of {length} tokens")
        if missing:
            return Failure(f"luci printed no run {missing[0]} of the prompt of {length} tokens")
        timings = []
        for key in keys:
            printed = len(self._tokens[key][0].split(","))
            if printed != self._output_tokens:
                return Failure(f"luci printed {printed} tokens, asked for {self._output_tokens}")
            taken, seconds, rate = self._prompt[key]
            if int(taken) != length:
                return Failure(f"luci took {taken} prompt tokens, asked for {length}")
            first, rest_tokens, rest_seconds = self._decode[key]
            timings.append(Timing(
                float(seconds),
                float(rate),
                float(first) * MS_PER_SECOND,
                float(rest_seconds) * MS_PER_SECOND / int(rest_tokens),
            ))
        return timings


class SpeedMeasurement:
    """One process of luci: a warm-up prompt, then every length, each repeated."""

    def __init__(self, args: argparse.Namespace, saved: list[dict]) -> None:
        self._args = args
        self._saved = saved

    def run(self, report: dict) -> str | Failure:
        luci = Luci.open(self._args)
        if isinstance(luci, Failure):
            return luci
        lengths = [self._args.chunk, *self._args.lengths]
        count = self._args.output_tokens
        ctx = max(self._args.ctx, max(lengths) + count)
        started = time.monotonic()
        output = luci.execute(
            [self._prompt(length) for length in lengths],
            count,
            ctx,
            ("--repeat", str(self._args.repeats)),
        )
        if isinstance(output, Failure):
            return output
        wall = time.monotonic() - started
        card = luci.card(output)
        if isinstance(card, Failure):
            output.print_log_tail()
            return card
        card_name, load = card
        lines = SpeedLines(output, count, self._args.repeats)
        load_seconds = lines.load_seconds()
        if isinstance(load_seconds, Failure):
            return load_seconds
        timings = []
        for number, length in enumerate(lengths, start=1):
            repeats = lines.repeats_of(number, length)
            if isinstance(repeats, Failure):
                return repeats
            timings.append(repeats)
        report.update(
            ctx=ctx,
            repeats=self._args.repeats,
            output_tokens=count,
            wall_seconds=wall,
            load_seconds=load_seconds,
            card=card_name,
            load=dataclasses.asdict(load),
            warm_up={
                "prompt_tokens": lengths[0],
                "repeats": [dataclasses.asdict(t) for t in timings[0]],
            },
        )
        self._print_warm_up(lengths[0], timings[0])
        report["lengths"] = [
            self._print_length(length, repeats)
            for length, repeats in zip(lengths[1:], timings[1:], strict=True)
        ]
        print(f"wall {wall:.1f} s, load {load_seconds:.1f} s")
        print(f"{card_name}: {load}", flush=True)
        return (
            f"SPEED MEASURED: {len(lengths) - 1} lengths, {self._args.repeats} repeats, "
            f"graphs {self._args.graphs}"
        )

    def _saved_of(self, length: int) -> dict | None:
        return next((s for s in self._saved if len(s["prompt_ids"]) == length), None)

    def _prompt(self, length: int) -> list[int]:
        """The saved prompt of this length, or the longest one repeated and cut."""
        saved = self._saved_of(length)
        if saved is not None:
            return saved["prompt_ids"]
        base = max((s["prompt_ids"] for s in self._saved), key=len)
        return (base * (length // len(base) + 1))[:length]

    @staticmethod
    def _print_warm_up(length: int, repeats: list[Timing]) -> None:
        seconds = " ".join(f"{t.prompt_seconds:.3f}" for t in repeats)
        print(f"warm-up, not measured: {length} tokens, prompt {seconds} s")
        print("tokens repeat prompt_s   tok/s first_ms ms/token   (* above 1.5 x median)")

    def _print_length(self, length: int, repeats: list[Timing]) -> dict:
        median = Timing(*(
            statistics.median(getattr(t, field.name) for t in repeats)
            for field in dataclasses.fields(Timing)
        ))
        for number, timing in enumerate(repeats, start=1):
            print(self._row(length, str(number), timing, median))
        saved = self._saved_of(length)
        old = None
        beside = "no saved number"
        if saved is not None:
            old = Speed(saved["prefill_tokens_per_sec"], saved["decode_tokens_per_sec"])
            beside = (
                f"saved: prompt {old.prefill:.1f} tok/s, "
                f"{MS_PER_SECOND / old.decode:.2f} ms/token"
            )
        print(f"{self._row(length, 'median', median, median)}   {beside}")
        return {
            "prompt_tokens": length,
            "repeats": [dataclasses.asdict(t) for t in repeats],
            "median": dataclasses.asdict(median),
            "saved_speed": None if old is None else dataclasses.asdict(old),
        }

    @staticmethod
    def _row(length: int, name: str, timing: Timing, median: Timing) -> str:
        def marked(value: float, middle: float, digits: int) -> str:
            mark = "*" if value > OUTLIER_FACTOR * middle else " "
            return f"{value:8.{digits}f}{mark}"

        return (
            f"{length:6d} {name:>6} "
            f"{marked(timing.prompt_seconds, median.prompt_seconds, 3)}"
            f"{timing.prompt_tokens_per_second:7.1f} "
            f"{marked(timing.first_step_ms, median.first_step_ms, 1)}"
            f"{marked(timing.later_token_ms, median.later_token_ms, 2)}"
        )


class Session:
    """One call of the script."""

    def __init__(self, args: argparse.Namespace) -> None:
        self._args = args
        self._report: dict = {
            "graphs": args.graphs, "chunk": args.chunk, "ctx": args.ctx,
        }
        if args.mode is Mode.TOKENS:
            self._report["prompts"] = []
        self._compared = 0
        self._tokens = 0
        self._skipped: list[str] = []
        self._differences: list[str] = []

    def report(self) -> dict:
        return self._report

    def verdict(self) -> str | Failure:
        """The last line of a green run, or what makes it red."""
        unfit = require_hip_graphs(self._args.luci) or require_free_card(self._args)
        if unfit:
            return unfit
        reference = Reference.open(self._args.reference)
        if isinstance(reference, Failure):
            return reference
        unfair = reference.mismatch(self._args)
        if unfair:
            return unfair
        if self._args.mode is Mode.SPEED:
            return SpeedMeasurement(self._args, reference.prompts()).run(self._report)
        failure = self._run_all(reference.prompts())
        if failure:
            return failure
        if self._differences:
            return Failure("tokens differ: " + "; ".join(self._differences))
        if self._compared == 0:
            return Failure("no prompt was compared")
        return (
            f"NO DIFFERENCE FOUND in {self._compared} prompts, {self._tokens} tokens. "
            f"NOT CHECKED: {self._open()}"
        )

    def _run_all(self, saved: list[dict]) -> Failure | None:
        luci = Luci.open(self._args)
        if isinstance(luci, Failure):
            return luci
        for prompt in saved:
            failure = self._compare(luci, prompt)
            if failure:
                return failure
        return None if self._args.prompt_tokens is None else self._long(luci, saved)

    def _open(self) -> str:
        other = Graphs.OFF if Graphs(self._args.graphs) is Graphs.ON else Graphs.ON
        skipped = f"the saved prompts {', '.join(self._skipped)}, " if self._skipped else ""
        long = "the tokens of the long prompt, " if self._args.prompt_tokens else ""
        return (
            f"{skipped}{long}graphs {other.value}, the drafters, CUDA, the model file beyond "
            "its name, speed (not judged)"
        )

    def _compare(self, luci: Luci, saved: dict) -> Failure | None:
        name, prompt, expected = saved["name"], saved["prompt_ids"], saved["generated_ids"]
        if len(prompt) >= WAVEFRONT_CHUNKS * self._args.chunk or "wavefront" in saved.get(
            "prefill_paths", []
        ):
            print(f"{name}: skipped, {len(prompt)} tokens take the wavefront prefill there")
            self._skipped.append(name)
            return None
        if not expected:
            return Failure(f"the saved run of {name} has no tokens")
        run = luci.run(prompt, len(expected), self._args.ctx)
        if isinstance(run, Failure):
            return run
        difference = next(
            (i for i, (a, b) in enumerate(zip(expected, run.tokens, strict=True)) if a != b), None
        )
        self._compared += 1
        self._tokens += len(expected)
        if difference is None:
            print(f"{name}: {len(prompt)} prompt tokens, {len(expected)} tokens equal")
        else:
            text = (
                f"{name} at position {difference} (from 0): "
                f"saved {expected[difference]}, luci {run.tokens[difference]}"
            )
            print(f"{name}: DIFFERENT, {text}")
            print(f"last lines of the log of luci:\n{run.log_tail}")
            self._differences.append(text)
        old = Speed(saved["prefill_tokens_per_sec"], saved["decode_tokens_per_sec"])
        self._record(name, len(prompt), run, old, difference)
        return None

    def _long(self, luci: Luci, saved: list[dict]) -> Failure | None:
        """A prompt for load and speed: the longest saved one, repeated."""
        base = max((s["prompt_ids"] for s in saved), key=len)
        length = self._args.prompt_tokens
        prompt = (base * (length // len(base) + 1))[:length]
        count = max(len(s["generated_ids"]) for s in saved)
        ctx = max(self._args.ctx, length + count)
        print(f"long: {length} prompt tokens, {count} tokens, context {ctx}")
        run = luci.run(prompt, count, ctx)
        if isinstance(run, Failure):
            return run
        self._record("long", length, run, None, None)
        return None

    def _record(
        self, name: str, length: int, run: Run, old: Speed | None, difference: int | None
    ) -> None:
        for stage in ("prefill", "decode"):
            new = getattr(run.speed, stage)
            beside = "no saved number"
            if old is not None:
                before = getattr(old, stage)
                beside = f"saved {before:.1f}, {(new - before) / before:+.1%}"
            print(f"{name}: {stage} {new:.1f} tok/s ({beside})")
        print(f"{name}: {run.card_name}: {run.load}", flush=True)
        self._report["prompts"].append({
            "name": name,
            "prompt_tokens": length,
            "tokens": run.tokens,
            "first_difference": difference,
            "speed": dataclasses.asdict(run.speed),
            "saved_speed": None if old is None else dataclasses.asdict(old),
            "card": run.card_name,
            "load": dataclasses.asdict(run.load),
        })


def require_hip_graphs(program: Path) -> Failure | None:
    for folder in program.resolve().parents:
        cache = folder / "CMakeCache.txt"
        if cache.is_file():
            if re.search(r"^GGML_HIP_GRAPHS:\w+=ON$", cache.read_text(), re.MULTILINE):
                return None
            return Failure(f"GGML_HIP_GRAPHS is not ON in {cache}")
    return Failure(f"no CMakeCache.txt above {program}, GGML_HIP_GRAPHS is unknown")


def require_free_card(args: argparse.Namespace) -> Failure | None:
    """Names the processes that use the card and touches none of them."""
    rocm = {p.name for p in args.sysfs_root.glob("class/kfd/kfd/proc/*")}
    users = []
    for folder in args.proc_root.glob("[0-9]*"):
        try:
            name = (folder / "comm").read_text().strip()
        except OSError:
            continue
        if folder.name != str(os.getpid()) and (name in CARD_PROGRAMS or folder.name in rocm):
            users.append(f"{name} (pid {folder.name})")
    if users:
        return Failure(f"the card is in use by {', '.join(sorted(users))}")
    return None


def parse_args() -> argparse.Namespace:
    words = sys.argv[1:]
    mode = Mode.SPEED if words[:1] == [Mode.SPEED.value] else Mode.TOKENS
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--luci", type=Path, default=DEFAULT_PROGRAM, help="the program")
    parser.add_argument("--model", type=Path, required=True, help="the GGUF file")
    graphs = [g.value for g in Graphs]
    if mode is Mode.SPEED:
        words = words[1:]
        parser.add_argument("--graphs", choices=graphs, default=Graphs.ON.value)
    else:
        parser.add_argument("--graphs", choices=graphs, required=True)
    parser.add_argument("--chunk", type=int, default=OLD_CHUNK_TOKENS)
    parser.add_argument("--ctx", type=int, default=DEFAULT_CTX_TOKENS)
    if mode is Mode.SPEED:
        parser.add_argument("--lengths", default=DEFAULT_LENGTHS, help="tokens, by commas")
        parser.add_argument("--repeats", type=int, default=DEFAULT_REPEATS)
        parser.add_argument("--output-tokens", type=int, default=DEFAULT_OUTPUT_TOKENS)
    else:
        parser.add_argument("--prompt-tokens", type=int, help="also run a prompt of this length")
    parser.add_argument("--json", type=Path, help="write the numbers here")
    parser.add_argument("--reference", type=Path, help="default: the saved run of --graphs")
    parser.add_argument("--timeout", type=float, default=DEFAULT_TIMEOUT_SECONDS,
                        help="seconds for one run of luci")
    parser.add_argument("--sysfs-root", type=Path, default=Path("/sys"))
    parser.add_argument("--proc-root", type=Path, default=Path("/proc"))
    args = parser.parse_args(words)
    args.mode = mode
    if mode is Mode.TOKENS:
        if args.prompt_tokens is not None and args.prompt_tokens <= 0:
            parser.error("--prompt-tokens is a number above 0")
    else:
        try:
            args.lengths = [int(word) for word in args.lengths.split(",")]
        except ValueError:
            parser.error("--lengths are numbers above 0")
        if min(args.lengths) <= 0:
            parser.error("--lengths are numbers above 0")
        if args.repeats <= 0:
            parser.error("--repeats is a number above 0")
        if args.output_tokens < MIN_OUTPUT_TOKENS:
            parser.error(f"--output-tokens is at least {MIN_OUTPUT_TOKENS}")
    if args.reference is None:
        args.reference = REFERENCE_DIR / f"none.graphs-{args.graphs}.json"
    return args


def interrupt(number: int, _frame: object) -> None:
    raise Interrupted(signal.Signals(number).name)


def main() -> int:
    args = parse_args()
    for number in (signal.SIGINT, signal.SIGTERM, signal.SIGHUP):
        signal.signal(number, interrupt)
    session = Session(args)
    try:
        outcome = session.verdict()
    except Interrupted as caught:
        outcome = Failure(f"interrupted by {caught}")
    red = isinstance(outcome, Failure)
    line = f"REAL MODEL FAILED: {outcome.reason}" if red else outcome
    if args.json is not None:
        args.json.write_text(json.dumps({**session.report(), "verdict": line}, indent=1) + "\n")
    print(line, flush=True)
    return 1 if red else 0


if __name__ == "__main__":
    sys.exit(main())
