"""What the per-file ratchets share: how a baseline may change against its base commit.

A file's entry may not rise, with one exception: code moved between files takes
its entries along. An entry may rise if the total of its area does not. The
area is the top directory under server/src (`server/src/inkling2`, with its
subdirectories), so violations cannot move into another model or into common/.

Limit: this compares numbers, not code. A violation removed from one file and
a new one written in another file of the same area look like a move.
"""

from __future__ import annotations

from collections import defaultdict

AREA_DEPTH = 3  # server/src/<area>


def area(path: str) -> str:
    """The directory whose total bounds the entries of `path`."""
    return "/".join(path.split("/")[:-1][:AREA_DEPTH])


def raised(baseline: dict[str, int], base: dict[str, int]) -> dict[str, str]:
    """{path: reason} for each entry above its base, in an area whose total rose."""
    totals: dict[str, int] = defaultdict(int)
    base_totals: dict[str, int] = defaultdict(int)
    for path, n in baseline.items():
        totals[area(path)] += n
    for path, n in base.items():
        base_totals[area(path)] += n
    reasons: dict[str, str] = {}
    for path, n in sorted(baseline.items()):
        a = area(path)
        if n > base.get(path, 0) and totals[a] > base_totals[a]:
            reasons[path] = (
                f"baseline raised from {base.get(path, 0)} to {n} and the total of "
                f"{a or 'its directory'} from {base_totals[a]} to {totals[a]}; "
                "an entry may rise only for code moved within that directory"
            )
    return reasons
