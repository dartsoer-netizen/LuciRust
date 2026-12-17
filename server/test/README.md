# Tests

How the server's tests are organized, how to run them, and what CI runs.
Commands assume the repository root and a build in `server/build`; use your
own build dir (for example `server/build-hip`) in its place.

## Layout

| Path | What |
| --- | --- |
| `server/test/unit/` | C++ unit tests: plain executables and CppUnit binaries (`test_unit_main.cpp`, `CppUnitTestFramework.hpp`) |
| `server/test/smoke/` | C++ smoke programs that run a real model; built, not registered with CTest |
| `server/test/support/` | model-agnostic graph-fingerprint support (library `luce_test_support`, see [Graph fingerprint tests](#graph-fingerprint-tests)) |
| `server/test/fixtures/` | checked-in expected outputs (for example `inkling2_fingerprint/`) |
| `server/test/python/` | pytest suites: CLI, tokenizer, server integration |
| `server/test/chat_golden/`, `server/test/pflash/` | suites with their own README |
| `server/test/scripts/` | helper scripts for running and comparing tests |
| `server/test/*.h` | shared helpers: `scoped_env.h` (set/unset env vars for a scope), `model_test_paths.h`, `host_check.h` |

## What CI runs

GitHub CI runs only on GitHub-hosted runners, with no GPU and no model files:

```bash
uv run pytest -q -m "not server and not model and not slow"
cmake --build server/build --target check-cpu -j$(nproc)
```

`check-cpu` builds every test labelled `cpu` and runs `ctest -L cpu`. The
Windows job also runs `test_platform_compat`. GPU and model tests are run by
hand.

## C++ tests

### Labels

- `cpu`: safe on a machine with no GPU and no model files; part of `check-cpu`.
  It does **not** mean the test never touches a GPU: some `cpu` tests (for
  example `test_cuda_copy_batch`) use a GPU when one is present and skip
  otherwise.
- `gpu`: needs a GPU; not in CI.
- Unlabelled tests are not run by any target; run them with `ctest -R`.

### Running

```bash
cmake --build server/build --target check-cpu                 # all cpu tests
ctest --test-dir server/build -L cpu --output-on-failure      # same, without the build step
ctest --test-dir server/build -R <regex> --output-on-failure  # one test or a group
```

CppUnit binaries are registered once per case, as
`<target>.<Fixture>.<case>`, so `-R` can select a single case.

Exit code **77 means skipped** (`SKIP_RETURN_CODE 77`), for example a GPU test
with no GPU or a model test with no model. CTest prints `***Skipped`. Skipped
is not passed: when reporting results, list skips separately.

### Model tests

Tests that need GGUF files read their paths from environment variables
(`server/test/model_test_paths.h`): `LUCE_TEST_MODEL_QWEN35`,
`LUCE_TEST_MODEL_DRAFT`, `LUCE_TEST_MODEL_DEEPSEEK4`, `LUCE_TEST_MODEL_LAGUNA`.
Without them those tests skip.

### Machines with more than one GPU

A local build compiles kernels only for the architectures it was configured
with (`LUCE_HIP_ARCHITECTURES`, `CMAKE_CUDA_ARCHITECTURES`). If the machine has
a second GPU the build has no kernels for (for example an R9700 (gfx1201)
plus an integrated gfx1036), tests that use a second device fail with
`invalid kernel file` or `failed on GPU device 1`. Hide the other device:

```bash
HIP_VISIBLE_DEVICES=0 cmake --build server/build-hip --target check-cpu
```

The two-device tests then skip. Keep the setting the same in every run you
compare.

### Adding a CPU test

A new C++ test that is safe with no GPU must end up in `check-cpu`, in one of
three ways (all in `server/CMakeLists.txt`):

1. a plain test registered by the generic unit-test loop: add its ctest name to
   `_luce_cpu_ctest_names`;
2. a CppUnit binary: add its target to `_luce_cpu_cppunit_targets` (every
   discovered case gets the `cpu` label);
3. a test registered by hand with `add_test`: set `LABELS cpu` at the
   `add_test` site and `list(APPEND _luce_cpu_test_targets <target>)`, so
   `check-cpu` builds it.

Some ctest names differ from target names (`test_paged_kv_pool` →
`paged_kv_pool`).

## Comparing failures against main

When `check-cpu` fails locally, check whether the same tests also fail without
your change before blaming it:

```bash
bash server/test/scripts/compare_check_cpu.sh -n 3 -- \
  -DLUCE_GPU_BACKEND=hip -DLUCE_HIP_ARCHITECTURES=gfx1201 \
  -DLUCE_ENABLE_BSA=OFF -DLUCE_FA_ALL_QUANTS=OFF
```

It builds a worktree of `origin/main` (`-b <ref>` for another base) and the
current checkout (in `server/build-compare`) with the same CMake args, runs
`check-cpu` N times on each side, one after the other, and writes
`summary.txt`: per run the failed and the skipped tests, then a
`base / head` fail count per test. It passes the environment through
unchanged, so `HIP_VISIBLE_DEVICES` must match the run you are comparing with.

## Graph fingerprint tests

A graph fingerprint test checks that a model's graph builders keep producing
the same ggml graphs, so a refactor can prove it changed no graph. It runs on
CPU with no GPU, model, Python or network: it writes a small synthetic model
to a temp dir, loads it onto a backend that records graphs instead of
computing them, drives the graph builders, and compares the recorded text
byte for byte with checked-in fixtures.

### Shared support (`server/test/support/`)

The static library `luce_test_support` holds the model-agnostic half. It has
no model names and includes no model headers; its own CPU test is
`test_fingerprint_support` (ctest `fingerprint_support`).

- `recording_backend.*`: a ggml backend with one host buffer type whose
  `graph_compute` serializes the graph instead of computing; read-backs
  return zeros, so graphs that depend on read-back data take the same branch
  on every run. `recording_start` / `pause` / `resume` / `stop`. While
  recording it also logs every `set_tensor` upload (the tensor's place in the
  next graph, the byte range and an FNV-1a hash of the bytes), returned by
  `recording_uploads`; the format is documented in the header.
- `graph_fingerprint.*`: the text format (documented in the header),
  `serialize_graph`, the parser and the strict comparison: line by line. Two
  uses of one tensor point to the same `L<i>`, so a graph that reads the
  wrong tensor fails. `--scan-op-params` reports op_params that look like
  pointers, which would make a fingerprint differ from run to run.
- `model_writers.*`: `GgufWriter`, `SafetensorsWriter` and
  `write_torch_f32_vector_pt`, which write zero-filled GGUF, safetensors and
  minimal PyTorch `.pt` files.
- `fingerprint_harness.*`: `TempDir`, `read_file` / `write_file`,
  `clear_luce_env`, the command-line options and `run_fingerprint_suite`,
  which runs each scenario, records it and compares it with its fixture or
  rewrites the fixture with `--update`. A suite with `record_uploads` also
  compares the uploads with `<scenario>.values.txt` next to the graph fixture.

Every fingerprint test takes the same options:

```bash
build/test_<model>_graph_fingerprint                     # all scenarios
build/test_<model>_graph_fingerprint --only=wavefront    # scenarios whose id contains the text
build/test_<model>_graph_fingerprint --dump=/tmp/fp      # also write what was recorded
build/test_<model>_graph_fingerprint --fixtures=<dir>    # another fixture dir
build/test_<model>_graph_fingerprint --update            # rewrite the fixtures
build/test_<model>_graph_fingerprint --scan-op-params    # report pointer-like op_params
```

A failure means the graphs changed. If the change is intended, rewrite the
fixtures with `--update` and commit them with the change that caused it, so
the diff shows the graph change; never update them just to make the test pass.

### Inkling2

`test_inkling2_graph_fingerprint` covers the Inkling2 graph builders
(single-GPU path). The Inkling2-specific half lives in `server/test/unit/`:

- `inkling2_synthetic_model.*` writes a small synthetic Inkling 2 model
  (GGUF, DSpark safetensors, 2DSD drafter) with the real topology and small
  widths, in two variants: `fused` (all Q8_0) and `mixed` (no `wqgrs`, no
  `wk_dyn`).
- `inkling2_tensor_names.*` names every persistent tensor of the model and
  cache after the struct field that holds it (`blk.5.wqgrs`, `cache.k.3`);
  loading fails if one is left unnamed. Leafs the graph builder creates
  without a name (inputs, wavefront ring buffers) keep ggml's positional
  names (`leaf_12`), which depend on build order.
- `test_inkling2_graph_fingerprint.cpp` holds the scenarios and `main`.

Each scenario is compared with
`server/test/fixtures/inkling2_fingerprint/<variant>/<scenario>.txt`:
chunked prefill, decode (also with top-candidate sampling), verify + rollback,
prefill chunks at T=4, 12 and 24, wavefront with 2, 3 and 6 chunks in both
variants (6 replays all cached stage graphs), DSpark, and 2DSD. The test also checks that the
prefill-chunk graphs at T=4, 12 and 24 use different kernels, where the
builder's T <= 8 and T <= 16 thresholds switch. The values each scenario
uploads are compared with `<variant>/<scenario>.values.txt`, so a refactor
that keeps the graphs but uploads different positions, masks or indices fails
too.

The ctest `inkling2_graph_fingerprint` (label `cpu`) runs all scenarios.

### Adding a fingerprint test for another model

Reuse `luce_test_support` as is; write only what is specific to the model,
in `server/test/unit/`:

1. **Synthetic model** (`<model>_synthetic_model.*`): write the files the
   model's loader reads with `GgufWriter` / `SafetensorsWriter` /
   `write_torch_f32_vector_pt`. Keep the real topology (layer count and
   kinds, every tensor the loader requires, the metadata keys it reads) and
   shrink only the widths; values stay zero. Add variants where the loader
   picks different weights or kernels by tensor type.
2. **Tensor names** (`<model>_tensor_names.*`): after loading, give every
   persistent tensor the loader or cache creates without a file name a name
   derived from the field that holds it, and fail the load if one is left
   with an empty or ggml-generated name. Otherwise fingerprints cannot tell
   one layer's cache from another's.
3. **Scenarios and `main`** (`test_<model>_graph_fingerprint.cpp`): one
   `FingerprintScenario` per graph-builder path (prefill, decode, verify,
   speculative paths, chunk sizes on both sides of every size threshold).
   `prepare` loads the model onto the recording backend and runs unrecorded
   set-up (a prefill before a decode); the returned body makes the calls
   whose graphs are the fingerprint, using `recording_pause` /
   `recording_resume` around set-up calls inside it. `main` parses the
   options, writes the synthetic model to a `TempDir`, and calls
   `run_fingerprint_suite` with a header such as
   `"<model> graph fingerprint v1"`.
4. **CMake**: an executable linked with `luce_test_support`, the model's
   sources and the GPU backend target, a compile definition for its fixture
   dir (`server/test/fixtures/<model>_fingerprint`), `add_test` with label
   `cpu`, appended to `_luce_cpu_test_targets` (see
   `test_inkling2_graph_fingerprint` in `server/CMakeLists.txt`).
5. **Fixtures**: run once with `--update` on the code before the refactor,
   check that a second run passes, and commit the fixtures on their own,
   before the change they guard.

## Python tests

```bash
uv run pytest -q -m "not server and not model and not slow"       # what CI runs
uv run pytest server/test/python/test_run_cli.py::<test_name> -v   # one test
uv run pytest server/test/python/test_server_integration.py --base-url http://localhost:8080
uv run pytest server/test/python/test_server_integration.py --launch <model.gguf>
```

Markers: `server` (needs a running `luce_server`), `model` (needs GGUF files),
`slow`.

## Coverage

See [`server/docs/COVERAGE.md`](../docs/COVERAGE.md).
