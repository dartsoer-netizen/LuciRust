"""Compiler launcher: run the compiler through sccache, except for listed sources.

CMake has no per-source compiler launcher, so the Windows CUDA job uses this as
CMAKE_CUDA_COMPILER_LAUNCHER. Usage: sccache_launcher.py <compiler> <args...>

mmvq.cu: compiled through the sccache server on the Windows runner it never
finishes (still running after 64 minutes in run 49624215215), while nvcc alone
builds it in about 8 minutes. It is compiled directly, without the cache.
"""

from __future__ import annotations

import os
import shlex
import subprocess
import sys

UNCACHED_SOURCES = frozenset({"mmvq.cu"})


def _tokens(args: list[str]) -> list[str]:
    """The arguments, with the contents of any @response file expanded."""
    out: list[str] = []
    for arg in args:
        if arg.startswith("@") and os.path.isfile(arg[1:]):
            with open(arg[1:], encoding="utf-8", errors="replace") as f:
                out.extend(shlex.split(f.read(), posix=False))
        else:
            out.append(arg)
    return out


def is_uncached(args: list[str]) -> bool:
    for token in _tokens(args):
        name = os.path.basename(token.strip('"').replace("\\", "/"))
        if name in UNCACHED_SOURCES:
            return True
    return False


def main(argv: list[str]) -> int:
    if not argv:
        print("usage: sccache_launcher.py <compiler> <args...>", file=sys.stderr)
        return 2
    cmd = argv if is_uncached(argv[1:]) else [os.environ.get("SCCACHE_PATH", "sccache"), *argv]
    return subprocess.call(cmd)


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
