#!/usr/bin/env python3
"""Function-length metric for the Inkling2 graph builders (report only).

For each file it prints the longest function, how many functions are longer
than 200 lines and how many are longer than 100 lines. The default files are
FILES; pass other paths to measure those instead.

Counting rule:
- Comments, string/character literals and preprocessor lines are blanked first
  (offsets and newlines kept), so braces in them do not count.
- A function is a brace block opened at namespace or class scope whose head
  (the text since the previous `;`, `{` or `}` at that scope) contains `)` and
  is not a class, struct, union, enum or namespace head and does not end in `=`.
  Methods defined inside a class body are functions too.
- Its length is the number of lines from the first line of its head (the
  return type, or `template <...>`) to the line of its closing brace,
  inclusive. Blank lines and comments inside count; comments before the head
  do not.
- Every brace block inside a function body (lambdas, local classes, control
  flow) belongs to the enclosing function: a lambda is counted in the function
  that contains it, never on its own.
- In a constructor's member-initializer list, a braced initializer such as
  `: a_{x}` is part of the head, not the body.

Limits: macros that expand to braces or function definitions are not seen;
`auto f() -> T {` with a trailing return type ending in an identifier is
treated as a function (correct), but a member initializer written `a_ {x}`
after a trailing return type would not be. Raw string literals are not
recognised; no measured file has one.

Usage: function_length.py [--json] [FILE ...]
"""

from __future__ import annotations

import argparse
import json
import re
import sys
from dataclasses import dataclass
from pathlib import Path

FILES = (
    "server/src/inkling2/inkling2_graph.cpp",
    "server/src/inkling2/inkling2_2dsd_graph.cpp",
    "server/src/inkling2/inkling2_2dsd_draft.cpp",
)
THRESHOLDS = (200, 100)

_NON_FUNCTION_HEAD = re.compile(r"\b(?:class|struct|union|enum|namespace)\b")
_MEM_INIT_COLON = re.compile(r"\)[^;{}]*?(?<!:):(?!:)")
_BODY_PRECEDERS = {"const", "noexcept", "override", "final", "mutable", "try", "volatile"}
_NAME = re.compile(r"([~\w:]+)\s*(?:<[^()]*>)?\s*\(")


def blank_code(source: str) -> str:
    """Blank comments, string/char literals and preprocessor lines, keeping offsets."""
    out: list[str] = []
    i, n = 0, len(source)
    while i < n:
        if source.startswith("//", i):
            j = source.find("\n", i)
            j = n if j < 0 else j
        elif source.startswith("/*", i):
            j = source.find("*/", i + 2)
            j = n if j < 0 else j + 2
        elif source[i] == '"' or (source[i] == "'" and not (i > 0 and source[i - 1].isalnum())):
            # A quote after an alphanumeric is a digit separator (1'000), not a literal.
            j = i + 1
            while j < n and source[j] != source[i] and source[j] != "\n":
                j += 2 if source[j] == "\\" else 1
            j = min(j + 1, n)
        else:
            out.append(source[i])
            i += 1
            continue
        out.append(re.sub(r"[^\n]", " ", source[i:j]))
        i = j
    code = "".join(out)
    return re.sub(r"(?m)^[ \t]*#.*$", lambda m: " " * len(m.group()), code)


@dataclass(frozen=True)
class Function:
    name: str
    line: int
    length: int


def _is_member_init_brace(head: str) -> bool:
    """True when `{` closes a member-initializer item (`: a_{x}`), not a body."""
    if not _MEM_INIT_COLON.search(head):
        return False
    tail = head.rstrip()
    if not tail or not (tail[-1].isalnum() or tail[-1] in "_>"):
        return False
    word = re.search(r"(\w+)\s*$", tail)
    return not (word and word.group(1) in _BODY_PRECEDERS)


def functions(source: str) -> list[Function]:
    """Every function definition in `source`, in order of its closing brace."""
    code = blank_code(source)
    found: list[Function] = []
    # (kind, start offset, name): f = function body, b = block inside one,
    # i = member-initializer brace, c = container or initializer at file scope.
    stack: list[tuple[str, int, str]] = []
    seg = 0
    for i, ch in enumerate(code):
        if ch == "{":
            head = code[seg:i]
            if stack and stack[-1][0] in "fb":
                stack.append(("b", i, ""))
                seg = i + 1
            elif ")" in head and _is_member_init_brace(head):
                stack.append(("i", i, ""))
            elif (
                ")" in head
                and not _NON_FUNCTION_HEAD.search(head)
                and not head.rstrip().endswith("=")
            ):
                start = seg + len(head) - len(head.lstrip())
                name = _NAME.findall(head)
                stack.append(("f", start, name[0] if name else "?"))
                seg = i + 1
            else:
                stack.append(("c", i, ""))
                seg = i + 1
        elif ch == "}":
            if not stack:
                continue
            kind, start, name = stack.pop()
            if kind == "f":
                first = code.count("\n", 0, start) + 1
                last = code.count("\n", 0, i) + 1
                found.append(Function(name, first, last - first + 1))
            if kind != "i":
                seg = i + 1
        elif ch == ";" and not (stack and stack[-1][0] in "fbi"):
            seg = i + 1
    return found


def summarize(fns: list[Function]) -> dict[str, object]:
    longest = max(fns, key=lambda f: f.length, default=None)
    out: dict[str, object] = {
        "longest": longest.length if longest else 0,
        "longest_name": longest.name if longest else "",
        "longest_line": longest.line if longest else 0,
    }
    for t in THRESHOLDS:
        out[f"over_{t}"] = sum(1 for f in fns if f.length > t)
    return out


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n", 1)[0])
    parser.add_argument("files", nargs="*", default=list(FILES))
    parser.add_argument("--json", action="store_true", help="print JSON instead of a table")
    args = parser.parse_args(argv)

    report: dict[str, dict[str, object]] = {}
    for f in args.files:
        path = Path(f)
        if not path.is_file():
            print(f"function_length: no such file: {f}", file=sys.stderr)
            return 2
        report[f] = summarize(functions(path.read_text(encoding="utf-8", errors="replace")))

    if args.json:
        print(json.dumps(report, indent=2))
        return 0
    print("file  longest/over200/over100  (longest function)")
    for f, r in report.items():
        print(
            f"{f}  {r['longest']}/{r['over_200']}/{r['over_100']}"
            f"  ({r['longest_name']}, line {r['longest_line']})"
        )
    return 0


if __name__ == "__main__":
    sys.exit(main())
