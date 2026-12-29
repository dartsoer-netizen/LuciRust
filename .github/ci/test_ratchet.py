"""Tests for ratchet.py."""

from __future__ import annotations

import pytest
from ratchet import area, raised

SRC = "server/src"
A, B = f"{SRC}/inkling2/a.cpp", f"{SRC}/inkling2/b.cpp"
OPS = f"{SRC}/inkling2/ops/c.h"
COMMON = f"{SRC}/common/graph/d.cpp"


def test_area_is_the_top_directory_under_src() -> None:
    assert area(A) == area(OPS) == f"{SRC}/inkling2"
    assert area(COMMON) == f"{SRC}/common"
    assert area(f"{SRC}/internal.h") == SRC
    assert area("a.cpp") == ""


@pytest.mark.parametrize(
    ("baseline", "base", "fails"),
    [
        ({A: 3}, {A: 3}, []),
        ({A: 2}, {A: 3}, []),
        ({A: 4}, {A: 3}, [A]),
        ({B: 1}, {}, [B]),
        ({B: 3}, {A: 3}, []),  # renamed
        ({A: 1, OPS: 2}, {A: 3}, []),  # split
        ({A: 1, B: 1}, {A: 3}, []),  # split and partly cleaned
        ({A: 1, B: 3}, {A: 3}, [B]),  # moved, plus a new one
        ({A: 4, B: 0}, {A: 3, B: 1}, []),  # into an existing file
        ({COMMON: 3}, {A: 3}, [COMMON]),  # not into another area
    ],
)
def test_raised(baseline: dict[str, int], base: dict[str, int], fails: list[str]) -> None:
    assert list(raised(baseline, base)) == fails


def test_the_reason_names_both_totals() -> None:
    assert (
        "from 0 to 3 and the total of server/src/inkling2 from 3 to 4"
        in raised({A: 1, B: 3}, {A: 3})[B]
    )
