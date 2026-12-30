# Testing

What to run, when and how, for `new/`.

## When to run what

| When | Run | Who |
|---|---|---|
| While code is written | build, the tests of the changed folder, then clang-tidy on that folder | `coder` |
| Graphs, kernels, state or graph capture changed | the same folder in the HIP build too | `coder` |
| After every `coder`, and again after its fixes | `check.sh`, complete, and the verification of the code | `tester` |
| Before a commit | nothing new, if no code changed since the last complete `check.sh`; otherwise `check.sh` | main session |
| End of a part that changed what is computed or generated | a real model, comparison of the tokens | `tester` |
| Work on speed | a real model, mode `speed`, before and after | `reader` |
| A prompt of 16384 tokens | only when the user asks for it | `reader` |
| Python changed | the Python checks | `coder` |
| Only documents changed | nothing | |
| On a pull request | CI for `new/`: build and tests on the CPU, `cargo fmt`, clippy, clang-tidy 23.1.6 and the checks of names, includes and environment variables; the library with HIP on Windows. No GPU | GitHub |
| When `server/` changed | CI has only its build with CUDA on Windows and its Python tests, both started by hand in the Actions tab of GitHub. The check scripts in `.github/ci/` run without `--scope new` | the user |

## Rules

1. The first test that does not pass, and the first warning, stop the work. Fix it before anything else.
2. Never repeat a failed test to make it pass. A test that fails sometimes is a failed test.
3. Did not pass also means skipped, disabled, ignored, not run, or fewer tests than before. Two cases are expected, because the same tests run elsewhere: `app_gpu` is disabled in the CPU build and runs in the HIP build, and four Rust tests are ignored by `cargo test` and run through CTest. The proof is in the log of the CTest step: under `app_gpu` and `app_gpu_no_graphs` the tests of `cli.rs` end with 6 passed and 0 ignored.
4. One user of the GPU at a time: no two GPU runs together, no measurement beside a test, no running `llama-server`.
5. A real model is loaded once for each measurement. Count the loads before you start.
6. A result counts for the code it ran on. After a change of the code it is out of date.
7. Report the numbers as printed, `GGML_HIP_GRAPHS` for every GPU check, and what was not checked.

## No test disappears silently

A test that was written and then removed, even before a commit, is reported like any other change.

- `coder` reports every test and every case that it added, extended or removed.
- Only the user decides that a committed test is removed. A test that the same change added and dropped again is reported too, with the reason.
- `tester` compares this list with the diff against the base commit, and the number of tests with that of the last run. A test that is gone and not in the list is FAILED.
- Removed tests stand in the commit message, with their reasons.

No script checks this yet: `check_new_tests.py` finds a test file that is not registered, but not one that was deleted together with its registration, nor a case that is gone from a file.

## The tests of one folder

Build first, then name the folder:

```bash
cmake --build new/build -j8
ctest --test-dir new/build/luci/inkling2 --stop-on-failure --output-on-failure

# one test
ctest --test-dir new/build -R '^inkling2_wavefront_graphs$' --stop-on-failure --output-on-failure

# on the GPU, with graph capture and without
cmake --build new/build-hip -j8
HIP_VISIBLE_DEVICES=0 ctest --test-dir new/build-hip/luci/inkling2 --stop-on-failure --output-on-failure
HIP_VISIBLE_DEVICES=0 GGML_CUDA_DISABLE_GRAPHS=1 ctest --test-dir new/build-hip/luci/inkling2 --stop-on-failure --output-on-failure
```

| Changed | Folder in the build | What its tests cover |
|---|---|---|
| `new/luci/graph/` | `luci/graph` | the ggml wrapper, GGUF files, and probes: code that must not compile |
| `new/luci/inkling2/` | `luci/inkling2` | loader, schedule, engine, decoder; its graphs against the recorded ones |
| `new/luci/c_api/` | `luci/c_api` | the C interface |
| `new/app/` | `app` | the program `luci` |
| `new/tests/` | `tests` | the shared helpers: synthetic model, comparison of graphs |
| `new/luci/testing/` | `luci/testing/tests` | that the check helper turns red when it has to |
| `new/scripts/` | all of `new/build` | that `check.sh` and `real_model.py` turn red when they have to |

A change in a folder can break those that depend on it (`graph` → `inkling2` → `c_api` → `app`). After a change in `graph/`, run all of `new/build`.

## clang-tidy on one folder

```bash
cd new && run-clang-tidy -p build -j 8 -quiet '^.*/new/luci/inkling2/.*\.cpp$'
```

- It needs a configured `new/build`. The exit code must be 0 and the first line must name more than 0 files: a pattern that matches nothing also ends with 0.
- Every warning is a failure. Fix the code; no NOLINT, no change of `new/.clang-tidy`.
- `luci/graph` ends with 1, because its probes must not compile. Only the four errors that `known_findings` in `check.sh` lists are expected there.
- A header is checked through the files that include it. After a change of a header, run the folders that use it too.
- After `coder`, `check.sh` runs clang-tidy on all files and fails if one was left out.

## Everything

```bash
new/scripts/check.sh [log folder]          # about 90 s
new/scripts/check.sh --cpu [log folder]    # without the HIP build and the GPU
```

| Step | What it does | Seconds |
|---|---|---|
| `build` | both builds, fails on compiler warnings in our code | 4 |
| `ctest_cpu` | all tests of the CPU build | 8 |
| `ctest_gpu` | all tests of the HIP build, with graph capture | 18 |
| `ctest_gpu_no_graphs` | the same with `GGML_CUDA_DISABLE_GRAPHS=1` | 15 |
| `clang_tidy` | all files of `new/` | 45 |
| `ci`, `cargo`, `exports` | includes and test registration; format, clippy and tests of `app/`; symbols of `libluci` | below 1 |

Seconds are from 2026-12-29 on one machine, the build with a filled compiler cache. The exit code is the verdict, the last line says what was not checked. It does not see warnings of the linker and of CMake: look for them in the logs.

## Reference values

The test `inkling2_target_graph` prints hashes of the logits, the greedy token and the taps of the synthetic model. With graph capture on and off they must be equal. On an RX 9070 XT the fused `decode_t1` gives 08dad03df24dca60. `check.sh` does not compare this value.

A difference in the recorded graphs (`new/tests/fixtures/`) stops the work: report the scenario and the node.

## A real model

It needs the HIP build with `GGML_HIP_GRAPHS=ON` and a free card. Each command loads the model once:

```bash
new/scripts/real_model.py --model <file> --graphs on      # compares the tokens with the saved ones
new/scripts/real_model.py speed --model <file>            # times prompts of 69, 502, 1024 and 2048 tokens
```

- **Tokens** are compared with `new/tests/reference/inkling2/`, only for saved prompts shorter than two chunks: from two chunks on `old` runs the wavefront, which is task 12. Use the same chunk size on both sides, 1024 by default, and no drafter.
- **Why the cut of a prompt matters.** Past the sliding window, a cut that is not a multiple of 128 tokens changes the order of the sums in the attention kernel. Steps of at most 16 tokens use other kernels, whose results differ by about 1e-3 to 1e-2 in the first layer. So the greedy token can depend on the cut.
- The run fails if the card shows no load. A difference in speed is printed, not judged.
- `--graphs off` runs without graph capture. `--prompt-tokens 16384` runs a long prompt, for its speed only.
- `speed` repeats each prompt in one process after a warm-up, compares no tokens and marks a value above 1.5 times the median. Its options: `--lengths`, `--repeats`, `--output-tokens`, `--graphs off`, `--json`.

The measurements are in [speed.md](speed.md).

## Python

Everything runs from `.venv` in the project, with the versions of `uv.lock`:

```bash
uv sync --extra dev --locked                                # once, and after a change of uv.lock
uv run ruff check .                                         # what CI runs
uv run pytest -q -m "not server and not model and not slow"
```

- If a program of `.venv` does not start because its first line names a folder that is gone, the environment was copied. Install its package again: `uv sync --extra dev --locked --reinstall-package <name>`.
- `make lint` also checks the format and fails on 15 older test files. CI does not check it. Do not reformat them in passing.
