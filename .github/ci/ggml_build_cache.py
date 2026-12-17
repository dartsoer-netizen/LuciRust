"""Cache key and timestamp reset for reusing a ggml build between CI runs.

The Windows CUDA job restores the ggml part of the build tree (its objects and
libraries plus ninja's .ninja_log and .ninja_deps) from the GitHub cache, so
ninja finds ggml up to date and compiles only LuciRust's own sources.

key: a cache key that changes whenever a ggml object could change. It hashes
  every file under the ggml source tree, the exact commands ninja would run for
  the ggml targets (compiler paths with their versions, flags, defines, include
  directories), and any extra strings the caller passes (toolchain versions
  the commands do not show, such as the Windows SDK). The GGML_COMMIT value
  is left out: it is the repository's HEAD and reaches only ggml.c, so it
  would change the key on every commit. On a hit ninja sees that one command
  changed and rebuilds ggml.c alone.

age-inputs: a fresh checkout and a fresh toolkit install give every source and
  header the current time, newer than the restored objects, so ninja would
  rebuild them. On an exact key hit their contents are the ones the objects
  were built from, so their times are set to a fixed date in the past.

  python ggml_build_cache.py key --build server/build --source server/deps/llama.cpp/ggml \
      --targets ggml ggml-base ggml-cpu ggml-cuda \
      --extra "$ImageOS" "msvc-$VCToolsVersion" "sdk-$WindowsSDKVersion" "cuda-12.8.0"
  python ggml_build_cache.py age-inputs server/deps/llama.cpp/ggml "$CUDA_PATH/include"
"""

from __future__ import annotations

import argparse
import hashlib
import os
import re
import subprocess
import sys
from pathlib import Path

KEY_PREFIX = "ggml-build-v1"
# 2000-01-01T00:00:00Z: older than any build output the cache can hold.
OLD_MTIME = 946684800
# -DGGML_COMMIT="<short hash>[-dirty]", quoted and escaped per platform.
COMMIT_DEFINE = re.compile(r"(GGML_COMMIT=)\S+")


def tree_digest(root: Path) -> str:
    """sha256 over the relative path and contents of every file under root, in path order."""
    h = hashlib.sha256()
    for path in sorted(p for p in root.rglob("*") if p.is_file()):
        h.update(path.relative_to(root).as_posix().encode())
        h.update(b"\0")
        h.update(path.read_bytes())
        h.update(b"\0")
    return h.hexdigest()


def ninja_commands(build: Path, targets: list[str]) -> str:
    """The commands ninja would run to build targets from scratch, one per line."""
    out = subprocess.run(
        ["ninja", "-C", str(build), "-t", "commands", *targets],
        check=True,
        capture_output=True,
        text=True,
    )
    return out.stdout


def without_commit(commands: str) -> str:
    """commands with the GGML_COMMIT value replaced by a fixed placeholder."""
    return COMMIT_DEFINE.sub(r"\1<commit>", commands)


def digest(text: str) -> str:
    return hashlib.sha256(text.encode()).hexdigest()


def cache_key(source_digest: str, commands: str, extra: list[str]) -> str:
    h = hashlib.sha256()
    for part in (*extra, source_digest, commands):
        h.update(part.encode())
        h.update(b"\0")
    return f"{KEY_PREFIX}-{h.hexdigest()[:32]}"


def age_inputs(roots: list[Path]) -> int:
    """Set every file under roots to OLD_MTIME; returns how many files were set."""
    n = 0
    for root in roots:
        for path in root.rglob("*"):
            if path.is_file():
                os.utime(path, (OLD_MTIME, OLD_MTIME))
                n += 1
    return n


def main(argv: list[str]) -> int:
    p = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    sub = p.add_subparsers(dest="cmd", required=True)
    k = sub.add_parser("key", help="print key=<cache key> for $GITHUB_OUTPUT")
    k.add_argument("--build", type=Path, required=True)
    k.add_argument("--source", type=Path, required=True)
    k.add_argument("--targets", nargs="+", required=True)
    k.add_argument("--extra", nargs="*", default=[])
    a = sub.add_parser(
        "age-inputs", help="set file times under the given directories to 2000-01-01"
    )
    a.add_argument("roots", type=Path, nargs="+")
    args = p.parse_args(argv)

    if args.cmd == "key":
        source = tree_digest(args.source)
        commands = without_commit(ninja_commands(args.build, args.targets))
        # Each part's digest, so a miss shows which part changed.
        print(f"extra: {' '.join(args.extra)}", file=sys.stderr)
        print(f"source digest: {source[:16]}", file=sys.stderr)
        print(f"commands digest: {digest(commands)[:16]}", file=sys.stderr)
        print(f"key={cache_key(source, commands, args.extra)}")
        return 0
    missing = [r for r in args.roots if not r.is_dir()]
    if missing:
        print(f"not a directory: {', '.join(map(str, missing))}", file=sys.stderr)
        return 1
    print(f"set {age_inputs(args.roots)} files to 2000-01-01", file=sys.stderr)
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
