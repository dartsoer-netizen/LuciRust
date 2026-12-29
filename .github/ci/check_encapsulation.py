#!/usr/bin/env python3
"""Ratchet on encapsulation and ownership violations, read from the clang AST.

Rules (CLAUDE.md, "Rules for the refactor"): all data members are private
(Encapsulation); no cleanup functions or lambdas and no readiness flags
(Ownership).

Every C++ translation unit in compile_commands.json whose file is under
server/src is parsed with libclang. Declarations and calls whose location is
a file under server/src are counted per file in three categories:

- public_data: a non-static data member, or a non-const static data member,
  that code outside the class can reach: declared public (a `struct`'s
  default), in a class that is itself reachable (an anonymous struct or union
  inherits the access of its member slot).
- cleanup: a function or method named CLEANUP_PREFIXES alone or followed by
  `_` (`free_ring`, `release`, `clear_cache`), counted once at its definition
  (or, if no parsed unit defines it, at its first declaration); a variable of
  lambda type with such a name; and each call of either, when the callee is
  declared under server/src (std::vector::clear is not counted).
- readiness: a data member of type bool (or std::atomic<bool>) whose name,
  split at `_`, has a part in READINESS_WORDS (`built`, `weights_loaded_`,
  `is_valid`).

Each location counts once, however many units include it. Counts are compared
with BASELINE_PATH, {file: {category: count}}:

1. A count above its baseline fails; a file or category the baseline does not
   list has a baseline of 0.
2. A count below its baseline fails until the baseline is lowered in the same
   change, so the baseline always matches the tree.
3. With --base, a baseline entry higher than the one at the base commit fails,
   unless the total of its directory did not rise: moved code takes its entries
   along (ratchet.py). A base without a baseline file sets no limit.

A unit that does not parse fails the check. An OpenMP unit is compiled by GCC
there, and libclang has no omp.h of its own: the unit's compiler is asked for
its omp.h, and that directory is searched after all others (-idirafter), so
none of its other headers replaces one of clang's.

A file no parsed unit reaches is not compared: the build configuration decides
which files are compiled (CUDA and HIP builds differ), and this check sees only
those. CI compares against the CUDA build of the CI build job (ubuntu-24.04,
libclang 18; see .github/workflows/ci.yml), so the baseline must be that
build's: take baseline.json from the job's `encapsulation-report` artifact
(--report-dir), not a local build.

Limits:
- Code in inactive `#if` branches and in CUDA/HIP units (.cu) is not seen.
- A call through a function pointer, or to a dependent name in a template that
  is never resolved, is not counted.
- A renamed or moved file is a new file: move its baseline entry too.

Usage: check_encapsulation.py -p BUILD_DIR [--base REF]       (check)
       check_encapsulation.py -p BUILD_DIR --write-baseline   (rewrite the baseline)
       check_encapsulation.py -p BUILD_DIR --list             (every finding)
       check_encapsulation.py -p BUILD_DIR --report-dir DIR   (check, and also write
           DIR/findings.txt, as --list prints it, and DIR/baseline.json, as
           --write-baseline would write it)
Options: --libclang PATH (default: the clang Python package's own library),
         --resource-dir DIR (default: `clang -print-resource-dir` if clang is on PATH).
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
import subprocess
import sys
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass
from functools import cache
from pathlib import Path

from ratchet import raised

SRC = "server/src"
BASELINE_PATH = ".github/ci/encapsulation_baseline.json"
CATEGORIES = ("public_data", "cleanup", "readiness")
CLEANUP_PREFIXES = ("free", "release", "destroy", "clear")
READINESS_WORDS = frozenset({"built", "valid", "initialized", "loaded", "active"})
CPP_SUFFIXES = (".cpp", ".cc", ".cxx")
LAUNCHERS = frozenset({"sccache", "ccache"})


@dataclass(frozen=True, order=True)
class Finding:
    path: str  # repo-relative
    line: int
    column: int
    category: str
    what: str


def is_cleanup_name(name: str) -> bool:
    return any(name == p or name.startswith(p + "_") for p in CLEANUP_PREFIXES)


def is_readiness_name(name: str) -> bool:
    parts = name.lower().strip("_").split("_")
    if parts and parts[0] == "m":
        parts = parts[1:]
    return any(p in READINESS_WORDS for p in parts)


@cache
def openmp_include_dir(compiler: str) -> str | None:
    """Directory of the compiler's omp.h; None if it names none."""
    out = subprocess.run(
        [compiler, "-print-file-name=include/omp.h"], capture_output=True, text=True, check=True
    )
    header = Path(out.stdout.strip())  # GCC echoes the argument back when it has no such file
    return str(header.parent) if header.is_absolute() and header.is_file() else None


def unit_arguments(entry: dict, resource_dir: str | None) -> list[str]:
    """Compiler arguments of a compile_commands entry, without compiler, output and input."""
    import shlex

    args = list(entry["arguments"]) if "arguments" in entry else shlex.split(entry["command"])
    while args and Path(args[0]).name in LAUNCHERS:
        args = args[1:]
    compiler, args = args[0], args[1:]
    out: list[str] = []
    skip = False
    source = Path(entry["directory"], entry["file"]).resolve()
    for a in args:
        if skip:
            skip = False
            continue
        if a in ("-o", "-MF", "-MT", "-MQ"):
            skip = True
            continue
        if a in ("-c", "-MD", "-MMD"):
            continue
        if not a.startswith("-") and Path(entry["directory"], a).resolve() == source:
            continue
        out.append(a)
    if "-fopenmp" in out and (omp := openmp_include_dir(compiler)):
        out += ["-idirafter", omp]
    if resource_dir:
        out += ["-resource-dir", resource_dir]
    return out


class UnitScanner:
    """Findings in one translation unit; built in a worker process."""

    def __init__(self, src: Path, root: Path) -> None:
        import clang.cindex as ci

        self.ci = ci
        self.K = ci.CursorKind
        self.records = (
            ci.CursorKind.STRUCT_DECL,
            ci.CursorKind.UNION_DECL,
            ci.CursorKind.CLASS_DECL,
            ci.CursorKind.CLASS_TEMPLATE,
            ci.CursorKind.CLASS_TEMPLATE_PARTIAL_SPECIALIZATION,
        )
        self.src = src
        self.root = root
        self.findings: set[Finding] = set()
        self.covered: set[str] = set()
        self.cleanup_defs: dict[str, Finding] = {}  # USR -> definition or first declaration
        self._paths: dict[str, str | None] = {}

    def rel(self, location) -> str | None:
        f = location.file
        if f is None:
            return None
        name = f.name
        if name not in self._paths:
            p = Path(name).resolve()
            self._paths[name] = (
                p.relative_to(self.root).as_posix() if p.is_relative_to(self.src) else None
            )
        return self._paths[name]

    def add(self, cursor, category: str, what: str) -> None:
        rel = self.rel(cursor.location)
        if rel:
            loc = cursor.location
            self.findings.add(Finding(rel, loc.line, loc.column, category, what))

    def reachable(self, cursor) -> bool:
        """Whether code outside the class can name this member.

        A private or protected member is not reachable. A public member of a
        named class is. A member of an anonymous struct or union takes the
        access of the slot the anonymous record fills in its parent.
        """
        AS = self.ci.AccessSpecifier
        while True:
            parent = cursor.semantic_parent
            if parent is None or parent.kind not in self.records:
                return True
            if cursor.access_specifier in (AS.PRIVATE, AS.PROTECTED):
                return False
            if not parent.is_anonymous():
                return True
            cursor = parent

    @staticmethod
    def kind(cursor):
        """The kind of a cursor; None for one the bindings have no name for (some attributes)."""
        try:
            return cursor.kind
        except ValueError:
            return None

    def is_member_parent(self, cursor) -> bool:
        parent = cursor.semantic_parent
        return parent is not None and parent.kind in self.records

    def is_bool(self, t) -> bool:
        spelling = t.get_canonical().spelling.replace("const ", "").replace("volatile ", "")
        return spelling in ("bool", "_Bool", "std::atomic<bool>", "std::__atomic_base<bool>")

    def is_lambda_var(self, cursor) -> bool:
        return any(self.kind(c) == self.K.LAMBDA_EXPR for c in cursor.walk_preorder())

    def callee(self, call):
        """The declaration a call expression names, looking through implicit casts."""
        ref = call.referenced
        if ref is not None and ref.spelling != "operator()":
            return ref
        for child in call.get_children():
            for c in child.walk_preorder():
                if self.kind(c) == self.K.DECL_REF_EXPR and c.referenced is not None:
                    return c.referenced
            break
        return ref

    def visit(self, cursor) -> None:
        K = self.K
        for c in cursor.walk_preorder():
            kind = self.kind(c)
            if kind == K.FIELD_DECL:
                if self.rel(c.location) is None:
                    continue
                if self.reachable(c):
                    self.add(c, "public_data", c.spelling or "<anonymous>")
                if self.is_bool(c.type) and is_readiness_name(c.spelling):
                    self.add(c, "readiness", c.spelling)
            elif kind == K.VAR_DECL:
                if self.rel(c.location) is None:
                    continue
                if self.is_member_parent(c):
                    if not c.type.is_const_qualified() and self.reachable(c):
                        self.add(c, "public_data", c.spelling)
                    if self.is_bool(c.type) and is_readiness_name(c.spelling):
                        self.add(c, "readiness", c.spelling)
                elif is_cleanup_name(c.spelling) and self.is_lambda_var(c):
                    self.add(c, "cleanup", f"lambda {c.spelling}")
            elif kind in (K.FUNCTION_DECL, K.CXX_METHOD, K.FUNCTION_TEMPLATE):
                if not is_cleanup_name(c.spelling):
                    continue
                rel = self.rel(c.location)
                if rel is None:
                    continue
                usr = c.get_usr() or f"{rel}:{c.location.line}"
                loc = c.location
                f = Finding(rel, loc.line, loc.column, "cleanup", f"function {c.spelling}")
                if c.is_definition():
                    self.cleanup_defs[usr] = f
                else:
                    self.cleanup_defs.setdefault(usr + "#decl", f)
            elif kind == K.CALL_EXPR:
                if self.rel(c.location) is None:
                    continue
                target = self.callee(c)
                if target is None or not is_cleanup_name(target.spelling):
                    continue
                if self.rel(target.location) is None:
                    continue
                if target.kind == K.VAR_DECL and not self.is_lambda_var(target):
                    continue
                self.add(c, "cleanup", f"call {target.spelling}")

    def scan(self, path: str, args: list[str]) -> list[str]:
        """Parse one unit; returns fatal diagnostics."""
        index = self.ci.Index.create()
        tu = index.parse(path, args=args)
        errors = [str(d) for d in tu.diagnostics if d.severity >= self.ci.Diagnostic.Fatal]
        for inc in tu.get_includes():
            r = self.rel_name(inc.include.name)
            if r:
                self.covered.add(r)
        r = self.rel_name(path)
        if r:
            self.covered.add(r)
        self.visit(tu.cursor)
        return errors

    def rel_name(self, name: str) -> str | None:
        p = Path(name).resolve()
        return p.relative_to(self.root).as_posix() if p.is_relative_to(self.src) else None


def _init_worker(libclang: str | None) -> None:
    import clang.cindex as ci

    if libclang and not ci.Config.loaded:
        ci.Config.set_library_file(libclang)


def _scan_unit(job: tuple[str, str, list[str]]):
    root, path, args = job
    rootp = Path(root)
    scanner = UnitScanner((rootp / SRC).resolve(), rootp.resolve())
    errors = scanner.scan(path, args)
    return scanner.findings, scanner.cleanup_defs, scanner.covered, path, errors


def units(
    build_dir: Path, root: Path, resource_dir: str | None
) -> list[tuple[str, str, list[str]]]:
    """One (root, file, args) job per C++ source under server/src, first entry per file."""
    entries = json.loads((build_dir / "compile_commands.json").read_text(encoding="utf-8"))
    src = (root / SRC).resolve()
    jobs: dict[str, tuple[str, str, list[str]]] = {}
    for e in entries:
        path = Path(e["directory"], e["file"]).resolve()
        if path.suffix not in CPP_SUFFIXES or not path.is_relative_to(src):
            continue
        args = unit_arguments(e, resource_dir)
        if any(a in ("cuda", "hip") for a in args) or "-xhip" in args or "-xcuda" in args:
            continue
        jobs.setdefault(str(path), (str(root.resolve()), str(path), args))
    return [jobs[k] for k in sorted(jobs)]


def scan(
    build_dir: Path,
    root: Path,
    libclang: str | None,
    resource_dir: str | None,
    jobs: int,
) -> tuple[list[Finding], set[str], list[str]]:
    """(findings, covered files, fatal parse errors)."""
    findings: set[Finding] = set()
    defs: dict[str, Finding] = {}
    covered: set[str] = set()
    errors: list[str] = []
    work = units(build_dir, root, resource_dir)
    with ProcessPoolExecutor(
        max_workers=jobs, initializer=_init_worker, initargs=(libclang,)
    ) as ex:
        for f, d, cov, path, errs in ex.map(_scan_unit, work, chunksize=1):
            findings |= f
            for usr, finding in d.items():
                if not usr.endswith("#decl"):
                    defs[usr] = finding
                else:
                    defs.setdefault(usr, finding)
            covered |= cov
            errors += [f"{path}: {e}" for e in errs]
    # A function counts once: at its definition, else at its first declaration.
    defined = {u for u in defs if not u.endswith("#decl")}
    for usr, finding in defs.items():
        if usr.endswith("#decl") and usr[: -len("#decl")] in defined:
            continue
        findings.add(finding)
    return sorted(findings), covered, errors


def count(findings: list[Finding]) -> dict[str, dict[str, int]]:
    counts: dict[str, dict[str, int]] = defaultdict(lambda: defaultdict(int))
    for f in findings:
        counts[f.path][f.category] += 1
    return {p: dict(sorted(c.items())) for p, c in sorted(counts.items())}


def compare(
    counts: dict[str, dict[str, int]],
    baseline: dict[str, dict[str, int]],
    covered: set[str],
    base_baseline: dict[str, dict[str, int]] | None = None,
) -> list[str]:
    """Return one message per violation; empty when the tree meets the ratchet."""
    errors: list[str] = []
    for path in sorted(set(counts) | set(baseline)):
        if path not in counts and path not in covered:
            continue  # not compiled in this configuration
        have_c, allowed_c = counts.get(path, {}), baseline.get(path, {})
        for cat in CATEGORIES:
            have, allowed = have_c.get(cat, 0), allowed_c.get(cat, 0)
            if have > allowed:
                what = "a new file" if path not in baseline else f"baseline {allowed}"
                errors.append(f"{path}: {have} {cat} ({what})")
            elif have < allowed:
                errors.append(
                    f"{path}: {have} {cat}, baseline {allowed}: "
                    f"lower the baseline to {have} in {BASELINE_PATH}"
                )
    if base_baseline is not None:
        for cat in CATEGORIES:
            now = {path: cats.get(cat, 0) for path, cats in baseline.items()}
            before = {path: cats.get(cat, 0) for path, cats in base_baseline.items()}
            errors += [f"{path}: {cat} {why}" for path, why in raised(now, before).items()]
    return errors


def read_baseline_at(ref: str, root: Path) -> dict[str, dict[str, int]] | None:
    """The baseline at a commit; None if it did not exist there (the ratchet starts here)."""
    resolved = subprocess.run(
        ["git", "rev-parse", "--verify", "--quiet", f"{ref}^{{commit}}"],
        cwd=root,
        capture_output=True,
    )
    if resolved.returncode != 0:
        raise SystemExit(f"check_encapsulation: --base {ref} is not a commit in {root}")
    proc = subprocess.run(
        ["git", "show", f"{ref}:{BASELINE_PATH}"], cwd=root, capture_output=True, text=True
    )
    return json.loads(proc.stdout) if proc.returncode == 0 else None


def listing(findings: list[Finding], covered: set[str]) -> str:
    """Every finding, one per line, and a summary line."""
    counts = count(findings)
    total = sum(sum(c.values()) for c in counts.values())
    lines = [f"{f.path}:{f.line}:{f.column}: {f.category}: {f.what}" for f in findings]
    lines.append(f"{total} finding(s) in {len(counts)} file(s); {len(covered)} file(s) parsed")
    return "\n".join(lines) + "\n"


def write_report(
    out: Path, findings: list[Finding], covered: set[str], parse_errors: list[str]
) -> None:
    """findings.txt, baseline.json and, if any, parse_errors.txt in `out`."""
    out.mkdir(parents=True, exist_ok=True)
    (out / "findings.txt").write_text(listing(findings, covered), encoding="utf-8")
    (out / "baseline.json").write_text(
        json.dumps(count(findings), indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    if parse_errors:
        (out / "parse_errors.txt").write_text("\n".join(parse_errors) + "\n", encoding="utf-8")


def default_resource_dir() -> str | None:
    clang = shutil.which("clang")
    if not clang:
        return None
    out = subprocess.run([clang, "-print-resource-dir"], capture_output=True, text=True)
    if out.returncode != 0:
        return None
    return out.stdout.strip() or None


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n", 1)[0])
    parser.add_argument(
        "-p", dest="build_dir", required=True, help="dir with compile_commands.json"
    )
    parser.add_argument("--base", help="commit whose baseline this one may not exceed")
    parser.add_argument("--root", default=".", help="repository root (default: .)")
    parser.add_argument("--libclang", help="libclang shared library to load")
    parser.add_argument("--resource-dir", help="clang resource dir (builtin headers)")
    parser.add_argument("-j", "--jobs", type=int, default=os.cpu_count() or 1)
    parser.add_argument(
        "--write-baseline", action="store_true", help="rewrite the baseline from the tree"
    )
    parser.add_argument("--list", action="store_true", help="print every finding")
    parser.add_argument(
        "--report-dir", help="also write findings.txt and baseline.json for this tree here"
    )
    args = parser.parse_args(argv)

    root = Path(args.root)
    resource_dir = args.resource_dir or default_resource_dir()
    findings, covered, parse_errors = scan(
        Path(args.build_dir), root, args.libclang, resource_dir, args.jobs
    )
    if args.report_dir:
        write_report(Path(args.report_dir), findings, covered, parse_errors)
    if parse_errors:
        for e in parse_errors:
            print(f"::error::{e}" if "GITHUB_ACTIONS" in os.environ else e)
        print("check_encapsulation: fatal parse errors; counts would be incomplete")
        return 1
    counts = count(findings)
    total = sum(sum(c.values()) for c in counts.values())
    if args.list:
        print(listing(findings, covered), end="")
        return 0
    baseline_file = root / BASELINE_PATH
    if args.write_baseline:
        baseline_file.parent.mkdir(parents=True, exist_ok=True)
        baseline_file.write_text(
            json.dumps(counts, indent=2, sort_keys=True) + "\n", encoding="utf-8"
        )
        print(f"wrote {BASELINE_PATH}: {total} finding(s) in {len(counts)} file(s)")
        return 0

    baseline = json.loads(baseline_file.read_text(encoding="utf-8"))
    base = read_baseline_at(args.base, root) if args.base else None
    errors = compare(counts, baseline, covered, base)
    for e in errors:
        print(f"::error::{e}" if "GITHUB_ACTIONS" in os.environ else e)
    if not errors:
        print(f"encapsulation: {total} finding(s) in {len(counts)} file(s), at baseline")
    return 1 if errors else 0


if __name__ == "__main__":
    sys.exit(main())
