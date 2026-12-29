"""gdb script of inkling2_reference.py: log the token ids luce_server works on.

The server has no API for token ids, so this reads them from the process. Each
event is one JSON line in the file named by INKLING2_REFERENCE_EVENTS:

  {"prompt": [...]}   GenerateRequest::prompt, on entry to Inkling2Backend::run
  {"token": id}       every DaemonIO::emit of a token
  {"path": name}      entry to one of the prefill or drafting functions

Needs x86-64 Linux; no debug info. Speed measured under gdb is not used.
"""

import json
import os
import struct

import gdb

PATHS = {
    "luce::common::inkling2_prefill_wavefront": "wavefront",
    "luce::common::inkling2_2dsd_prefill_wavefront": "2dsd_wavefront",
}

events = open(os.environ["INKLING2_REFERENCE_EVENTS"], "a")  # noqa: SIM115


def log(event: dict) -> None:
    events.write(json.dumps(event) + "\n")
    events.flush()


def register(name: str) -> int:
    return int(gdb.parse_and_eval(f"(long)${name}"))


class Entry(gdb.Breakpoint):
    """Breaks on a function's first instruction, where the argument registers are intact."""

    def __init__(self, symbol: str) -> None:
        super().__init__(f"*'{symbol}'")


class Prompt(Entry):
    def stop(self) -> bool:
        # SysV: rdi = result slot, rsi = this, rdx = const GenerateRequest&,
        # whose first member is std::vector<int32_t> prompt (begin, end, ...).
        memory = gdb.selected_inferior()
        begin, end = struct.unpack("<QQ", bytes(memory.read_memory(register("rdx"), 16)))
        raw = bytes(memory.read_memory(begin, end - begin)) if end > begin else b""
        log({"prompt": list(struct.unpack(f"<{len(raw) // 4}i", raw))})
        return False


class Token(Entry):
    def stop(self) -> bool:
        # SysV: rdi = this, esi = the token; negative values are end markers.
        token = int(gdb.parse_and_eval("(int)$rsi"))
        if token >= 0:
            log({"token": token})
        return False


class Path(Entry):
    def __init__(self, symbol: str, name: str) -> None:
        super().__init__(symbol)
        self.name = name

    def stop(self) -> bool:
        log({"path": self.name})
        return False


# No symbol downloads from the network.
gdb.execute("set debuginfod enabled off")
gdb.execute("set pagination off")
gdb.execute("set print thread-events off")
for signal in ("SIGTERM", "SIGPIPE", "SIGUSR1", "SIGUSR2"):
    gdb.execute(f"handle {signal} nostop noprint pass")
Prompt("luce::common::Inkling2Backend::run")
Token("luce::common::DaemonIO::emit")
for symbol, name in PATHS.items():
    Path(symbol, name)
log({"ready": True})
gdb.execute("run")
