"""Tests for function_length.py."""

from __future__ import annotations

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import function_length as fl  # noqa: E402


def lengths(src: str) -> dict[str, int]:
    return {f.name: f.length for f in fl.functions(src)}


def test_length_runs_from_head_to_closing_brace() -> None:
    src = "// leading comment\nstatic int\nf(int a)\n{\n    return a;\n}\n"
    (fn,) = fl.functions(src)
    assert (fn.name, fn.line, fn.length) == ("f", 2, 5)


def test_lambda_counts_in_enclosing_function() -> None:
    src = "void g() {\n    auto l = [](int x) {\n        return x;\n    };\n    l(1);\n}\n"
    assert lengths(src) == {"g": 6}


def test_blocks_and_local_structs_inside_body() -> None:
    src = "int h() {\n    struct S { int f() { return 1; } };\n    if (1) {\n    }\n    return 0;\n}\n"
    assert lengths(src) == {"h": 6}


def test_namespace_class_and_methods() -> None:
    src = (
        "namespace a {\n"
        "struct S {\n"
        "    int x = 0;\n"
        "    int get() const {\n"
        "        return x;\n"
        "    }\n"
        "};\n"
        "void S2::run() noexcept {\n"
        "}\n"
        "}\n"
    )
    assert lengths(src) == {"get": 3, "S2::run": 2}


def test_braces_in_comments_literals_and_preprocessor_ignored() -> None:
    src = 'void f() {\n    const char * s = "{";  // }\n    /* { */\n#if X {\n#endif\n}\n'
    assert lengths(src) == {"f": 6}


def test_initializers_are_not_functions() -> None:
    src = "const int t[] = {\n    1, 2,\n};\nenum class E { A, B };\nint v = g(1);\n"
    assert fl.functions(src) == []


def test_member_initializer_braces_belong_to_head() -> None:
    src = "S::S(int a)\n    : a_{a}, b_(f(a)) {\n    run();\n}\n"
    assert lengths(src) == {"S::S": 4}


def test_template_head_counts() -> None:
    src = "template <typename T>\nT id(T x) {\n    return x;\n}\n"
    (fn,) = fl.functions(src)
    assert (fn.line, fn.length) == (1, 4)


def test_summarize_thresholds() -> None:
    fns = [fl.Function("a", 1, 250), fl.Function("b", 1, 150), fl.Function("c", 1, 100)]
    s = fl.summarize(fns)
    assert (s["longest"], s["over_200"], s["over_100"]) == (250, 1, 2)
    assert fl.summarize([])["longest"] == 0


def test_main_json_and_missing_file(tmp_path: Path, capsys) -> None:
    f = tmp_path / "x.cpp"
    f.write_text("void f() {\n}\n", encoding="utf-8")
    assert fl.main(["--json", str(f)]) == 0
    out = json.loads(capsys.readouterr().out)
    assert out[str(f)]["longest"] == 2
    assert fl.main([str(tmp_path / "missing.cpp")]) == 2
