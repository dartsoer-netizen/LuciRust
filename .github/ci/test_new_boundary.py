"""Tests for check_new_boundary.py, and the check of this tree."""

from __future__ import annotations

from pathlib import Path

import pytest
from check_new_boundary import REPO, main, violations


def write(root: Path, name: str, text: str = "") -> None:
    path = root / name
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text)


@pytest.fixture
def tree(tmp_path: Path) -> Path:
    write(tmp_path, "new/luci/graph/tensor.h")
    write(tmp_path, "server/src/common/sampler.h")
    write(tmp_path, "server/include/luce/engine.h")
    return tmp_path


@pytest.mark.parametrize(
    ("source", "line"),
    [
        ("new/luci/graph/tensor.cpp", "#include <luci/graph/tensor.h>"),
        ("new/luci/graph/tensor.cpp", '#include "tensor.h"'),
        ("new/luci/graph/tensor.cpp", "#include <ggml.h>"),
        ("new/luci/graph/ggml/context.cpp", "#include <ggml.h>"),
        ("new/luci/inkling2/tests/kernel_numbers.test.cpp", "#include <ggml.h>"),
        ("new/luci/graph/tensor.cpp", "#include <vector>"),
        ("new/luci/graph/tensor.cpp", '// #include "../server/src/common/sampler.h"'),
        ("server/src/common/sampler.cpp", '#include "../../include/luce/engine.h"'),
        ("server/src/common/sampler.cpp", "#include <luce/engine.h>"),
        ("new/luci/c_api/luci.cpp", "#include <luci/c_api/luci.h>"),
        ("new/luci/c_api/luci.cpp", "#include <luci/inkling2/engine.h>"),
        ("new/luci/c_api/luci.cpp", "#include <luci/graph/backend.h>"),
        ("new/luci/c_api/tests/a.test.cpp", '#include "luci.h"'),
        # Vendored code and build directories are not scanned.
        ("new/deps/llama.cpp/ggml/src/x.c", '#include "../include/ggml.h"'),
        ("new/build/generated.cpp", '#include "../x.h"'),
        ("server/build-hip/generated.cpp", "#include <luci/graph/tensor.h>"),
    ],
)
def test_allowed(tree: Path, source: str, line: str) -> None:
    write(tree, source, line + "\n")
    assert violations(tree) == []


@pytest.mark.parametrize(
    ("source", "line"),
    [
        ("new/luci/graph/a.cpp", '#include "../graph/tensor.h"'),
        ("new/luci/graph/a.cpp", "#include <luci/../luci/graph/tensor.h>"),
        ("new/luci/graph/a.cpp", '#include "../../../server/src/common/sampler.h"'),
        ("new/luci/graph/a.h", "#include <server/src/common/sampler.h>"),
        ("new/luci/graph/a.cpp", "#include <common/sampler.h>"),
        ("new/luci/graph/a.cpp", "#include <ggml.h>"),
        ("new/luci/graph/tensor.h", "#include <ggml.h>"),
        ("new/luci/inkling2/a.cpp", '#include "ggml-backend.h"'),
        ("new/luci/graph/a.cpp", "  #  include <luce/engine.h>"),
        ("new/luci/inkling2/a.cpp", "#include <deps/llama.cpp/ggml/include/ggml.h>"),
        ("new/luci/inkling2/build/a.cu", "#include <luce/engine.h>"),
        ("server/src/common/a.cpp", "#include <luci/graph/tensor.h>"),
        ("server/src/common/a.cpp", '#include "new/luci/graph/tensor.h"'),
        ("server/src/common/a.cu", '#include "../../../new/luci/graph/tensor.h"'),
        ("server/src/builder/a.h", '#include "luci/graph/tensor.h"'),
        ("new/luci/inkling2/ops/attention.cpp", "#include <ggml.h>"),
        ("new/luci/inkling2/ops/attention.cu", "#include <ggml-impl.h>"),
        ("new/luci/inkling2/tests/engine.test.cpp", "#include <ggml.h>"),
        ("new/luci/inkling2/a.cpp", "#include <luci/c_api/luci.h>"),
        ("new/luci/graph/a.cpp", "#include <luci/c_api/luci.h>"),
        ("new/luci/c_api/luci.cpp", "#include <ggml.h>"),
        ("new/luci/c_api/luci.cpp", "#include <luci/graph/ggml/device.h>"),
    ],
)
def test_rejected(tree: Path, source: str, line: str) -> None:
    write(tree, source, "// first line\n" + line + "\n")
    (found,) = violations(tree)
    assert found.startswith(f"{source}:2: ")


def test_exit_status(tree: Path, capsys: pytest.CaptureFixture[str]) -> None:
    assert main(["--root", str(tree)]) == 0
    write(tree, "server/src/a.cpp", "#include <luci/graph/tensor.h>\n")
    assert main(["--root", str(tree)]) == 1
    assert "server/src/a.cpp:1:" in capsys.readouterr().out


def test_this_tree() -> None:
    assert violations(REPO) == []
