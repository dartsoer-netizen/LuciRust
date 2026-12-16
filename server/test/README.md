# Tests

How the server's tests are organized, how to run them, and what CI runs.
Commands assume the repository root and a build in `server/build`; use your
own build dir (for example `server/build-hip`) in its place.

## Layout

| Path | What |
| --- | --- |
| `server/test/unit/` | C++ unit tests: plain executables and CppUnit binaries (`test_unit_main.cpp`, `CppUnitTestFramework.hpp`) |
| `server/test/smoke/` | C++ smoke programs that run a real model; built, not registered with CTest |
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

## Inkling2 graph fingerprint

`test_inkling2_graph_fingerprint` checks that the Inkling2 graph builders
(single-GPU path) keep producing the same ggml graphs. It runs on CPU with no
GPU, model, Python or network:

- `server/test/unit/inkling2_synthetic_model.*` writes a small synthetic
  Inkling 2 model (GGUF, DSpark safetensors, 2DSD drafter) to a temp dir on
  every run, in two variants: `fused` (all Q8_0) and `mixed` (no `wqgrs`, no
  `wk_dyn`).
- `server/test/unit/inkling2_recording_backend.*` is a ggml backend whose
  `graph_compute` serializes the graph instead of computing; read-backs
  return zeros.
- `server/test/unit/inkling2_fingerprint.*` defines the text format and the
  two comparisons: **strict** (line by line) and **canonical** (structural
  hash; tolerates a different but equivalent chain of views and a different
  build order).
- `server/test/unit/inkling2_tensor_names.*` names every persistent tensor
  after the struct field that holds it (`blk.5.wqgrs`, `cache.k.3`), so the
  fingerprints tell layers apart. The recorder writes a leaf the graph builder
  left unnamed after its first consumer (`in:GET_ROWS.1@token_embd.weight`).
  A fingerprint or fixture that still contains a ggml auto-name (`leaf_12`)
  fails the test.

Each scenario is compared with
`server/test/fixtures/inkling2_fingerprint/<variant>/<scenario>.txt`:
chunked prefill, decode (also with top-candidate sampling), verify + rollback,
verify at T=12 and T=24, wavefront with 2, 3 and 6 chunks (6 replays all
cached stage graphs), DSpark, and 2DSD. The test also checks that the verify
graphs at T=4, 12 and 24 use different kernels, where the builder's T <= 8 and
T <= 16 thresholds switch.

```bash
build/test_inkling2_graph_fingerprint                     # all scenarios, both modes
build/test_inkling2_graph_fingerprint --only=wavefront    # matching scenarios
build/test_inkling2_graph_fingerprint --mode=canonical    # one mode
build/test_inkling2_graph_fingerprint --dump=/tmp/fp      # also write what was recorded
build/test_inkling2_graph_fingerprint --update            # rewrite the fixtures
build/test_inkling2_graph_fingerprint --scan-op-params    # report pointer-like op_params
```

A failure means the graphs changed. If the change is intended, rewrite the
fixtures with `--update` and commit them with the change that caused it, so
the diff shows the graph change; never update them just to make the test pass.

ctests (label `cpu`):

- `inkling2_graph_fingerprint`: all scenarios.
- `inkling2_graph_fingerprint_mixed` (not on Windows): runs the `mixed`
  wavefront prefill in a child process and passes only if it dies by SIGSEGV,
  the known `wqgrs == nullptr` crash (#1114). When that crash is fixed this
  test fails and must be replaced with fingerprint scenarios.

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
