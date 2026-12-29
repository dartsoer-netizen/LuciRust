# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Project

LuciRust is a fork of [Luce-Org/lucebox](https://github.com/Luce-Org/lucebox) at `8dacf50`: a C++/HIP/CUDA LLM inference engine (`luce_server`) for the AMD R9700 (`gfx1201`) and Ryzen AI MAX+ iGPU (`gfx1151`), alone or together, with a CUDA build for NVIDIA. It serves the OpenAI Chat Completions / Responses and Anthropic Messages APIs on port 8080.

Nearly all code is in `server/`. The new engine is written in `new/` (see New engine). The root is a thin uv workspace + Docker + CI hub; `optimizations/` holds research prototypes. Only the project name changed in the fork: keep upstream's code-level names (`luce_server`, `LUCE_*`, CMake options, paths, model names, Hugging Face repos, Docker image names). Code in `new/` uses `luci`.

## Build

```bash
git submodule update --init --recursive

# AMD, both chips (add -DGGML_HIP_GRAPHS=ON for Flash-Next, LuceLoop, LuceQwen4)
cmake -S server -B server/build-hip -DCMAKE_BUILD_TYPE=Release \
  -DLUCE_GPU_BACKEND=hip -DLUCE_HIP_ARCHITECTURES="gfx1201;gfx1151"
cmake --build server/build-hip --target luce_server -j"$(nproc)"

# NVIDIA, fast dev build
cmake -B server/build -S server -DCMAKE_BUILD_TYPE=Release \
  -DCMAKE_CUDA_ARCHITECTURES=86 -DLUCE_ENABLE_BSA=OFF -DLUCE_FA_ALL_QUANTS=OFF
cmake --build server/build --target luce_server -j
```

Main CMake options: `LUCE_GPU_BACKEND` (`cuda`|`hip`), `LUCE_ENABLE_MIXED_CUDA_HIP`, `LUCE_CLUSTER`, `LUCE_FA_ALL_QUANTS` (3× compile time), `LUCE_ENABLE_BSA`, `LUCE_TESTS`, `LUCE_SERVER`. `luce_server --list-devices` shows GPU order; profiles expect R9700 = `hip:0`, iGPU = `hip:1`.

## Lint and tests

```bash
make sync                 # uv sync --extra dev
make lint                 # ruff check + format check; `make fix` to apply
make install-hooks        # pre-push: commit style, ruff, workflow YAML
bash scripts/check_uv_workspace.sh

uv run pytest -q -m "not server and not model and not slow"   # what CI runs
uv run pytest server/test/python/test_run_cli.py::<test_name> -v
uv run pytest server/test/python/test_server_integration.py --base-url http://localhost:8080
uv run pytest server/test/python/test_server_integration.py --launch <model.gguf>

cmake --build server/build --target check-cpu                        # CPU C++ tests, what CI runs
ctest --test-dir server/build -R <test> --output-on-failure          # one C++ test (77 = skip)
```

- Ruff covers only `scripts/`, `conftest.py`, `server/test/python/`, `.github/ci/`. Don't reformat other Python.
- Pytest markers: `server` (needs a running `luce_server`), `model` (needs GGUF files), `slow`.
- A new CPU-safe C++ test goes in `_luce_cpu_ctest_names` or `_luce_cpu_cppunit_targets` in `server/CMakeLists.txt`. Some ctest names differ from target names (`test_paged_kv_pool` → `paged_kv_pool`).
- CI runs only on GitHub-hosted runners, so GPU and model tests are run by hand.

## Architecture (server/src)

Read `server/docs/ENGINE_COMPONENTS.md` before touching serving. `ARCHITECTURE.md` and `DEVELOPER.md` describe an older design and are partly stale.

- **Startup**: `server/server_main.cpp` parses flags and applies a launch profile. `builder/` builds the `BackendPlan` (`backend_plan.cpp`), gates features per architecture (`feature_gate.cpp`) and picks the backend from the GGUF arch (`backend_factory.cpp`).
- **`ModelBackend`** (`common/model_backend.h`): one per model family (`qwen35`, `qwen35moe`, `qwen4exp`, `deepseek4`, `inkling2`, `gemma4`, `laguna`, `qwen3`, `bailingmoe3`, `moss_image`), owning weights, KV caches, snapshots and generation.
- **`LuceEngine`** (`engine/`): owns the backend and serving thread; runs the serial loop, or the batched `HttpServer::scheduler_loop` when the backend exposes a `BatchEngine` (`common/batching/`).
- **`HttpServer`** (`server/`): sockets, SSE, API adapters, chat templates, tool parsing, tokenizer, prefix cache, scheduler.
- **Speculative decoding**: `common/dflash/` (`DFlashTarget`), `common/ddtree.*`, MTP and DSpark heads in `common/`.
- **Placement**: `placement/`, `common/layer_split_*`, `common/moe_hybrid_*` (hot experts on the R9700, the rest on the iGPU or SSD), `common/backend_ipc.*` + `ipc/`, `cluster/`.
- **Long context**: PFlash (`pflash/`, `server/pflash_unified.*`) and KVFlash (`common/kvflash_*`).
- **Launch profiles**: model cards in `share/model_cards/`, read by `server/launch_profiles.h`. Profile values are defaults; CLI flags and set env vars win.
- **ggml**: `server/deps/llama.cpp/` is vendored with local kernel patches. Follow `VENDOR.md`: public declarations in `ggml/include`, no model-specific policy in generic kernels, new ops appended at the end.

## Workflow rules

- **Signed commits**: `main` requires verified signatures, pull requests, and code-owner review. Make commits with a signing key registered on GitHub, or through GitHub's GraphQL `createCommitOnBranch`, which GitHub signs.
- **`gh`**: always pass `-R dartsoer-netizen/LuciRust`. The `upstream` remote points at the upstream repo, and a bare `gh` command can resolve there.
- **Commit messages**: `type(scope): summary` with a lowercase scope; types `feat fix refactor perf docs test bench build chore ci revert`. Checked by `.github/ci/check_commit_messages.py`.
- **Env vars**: new features are CLI flags or defaults. A new `LUCE_*` / `GGML_*` env var must be documented in `server/docs/ENVIRONMENT.md`; `KILL SWITCH` / `BURN-IN` entries need `remove-by: YYYY-MM-DD` (`.github/ci/check_env_flags.py`).
- **CI plan**: when removing a workflow or moving a path, update `RULES` in `.github/ci/ci_plan.py`; a test checks every rule names an existing path.
- **Performance PRs**: before/after benchmarks on the same hardware plus an output-parity check. Keep kernel changes bit-identical to the path they replace, or say they are not.
- **PRs and commits**: one PR per group of related steps, one commit per step. Every commit builds and passes `check-cpu` on its own. Docs and build config go in their own commits.

## C++ style for new and refactored code

Existing code is mostly C with classes. Do not imitate it. Code you write or restructure follows these rules; code you only touch in passing keeps its style.

- **RAII.** A resource belongs to an object and is released in its destructor. No manual `free` / `delete` / `ggml_*_free` in new code. Hold ggml resources in the `ggml-cpp.h` wrappers (`ggml_context_ptr`, `ggml_gallocr_ptr`, `ggml_backend_buffer_ptr`, …). Early returns must be safe without cleanup code.
- **Release only in destructors.** Explicit calls to `ggml_free`, `ggml_gallocr_free`, `ggml_backend_buffer_free`, `ggml_backend_sched_free`, `ggml_backend_free`, `ggml_backend_event_free` and `retire_cuda_graph_arena` appear only in destructors of our RAII classes. Otherwise resources are held in `ggml-cpp.h` smart pointers (`ggml_context_ptr`, `ggml_gallocr_ptr`, `ggml_backend_buffer_ptr`, `ggml_backend_sched_ptr`, `ggml_backend_ptr`, …) owned by our classes. No explicit release at call sites, including error paths. `.github/ci/check_manual_frees.py` counts the calls outside destructors per file under `server/src/inkling2/` and `server/src/common/graph/`; the counts in `.github/ci/manual_frees_baseline.json` may only go down, and a change that removes calls lowers the baseline with them. For moved code see Ratchets below.
- **Complete after construction.** A constructor leaves the object fully usable. No `init()` methods, no half-built states, no "call X before Y".
- **Strict encapsulation.** All data members are private, with no exception for parameter or result bundles; the public surface is operations, not data. See Encapsulation below.
- **Choose variants at construction.** Which weights, kernels or paths an object uses is decided in its constructor, not by `if` in `forward` / per call. See Object model below.
- **Small functions.** One job per function; few branches. Long parameter lists become a parameter object.
- **Raw pointers only as ggml handles.** In `new/` a raw pointer appears only in `graph/` and `ops/`, as a non-owning ggml handle (`ggml_tensor *`, `ggml_context *`, `ggml_cgraph *`, `ggml_backend_t`, …); in `server/`, only at the ggml API boundary. Every such member or return value states in a comment that it is borrowed and who controls its lifetime. No `new` / `delete`. No pointer + count for arrays; take `std::span` (or a container when the callee keeps the elements). No raw pointers to our own objects; use references or values.
- **Inheritance only for real substitution** (e.g. `LayerState` with `LinearState` / `TreeState`). An interface appears with its second implementation, not before. One level of inheritance. No base classes for code sharing.
- **ggml C tables** (`ggml_backend_i`, `ggml_backend_buffer_i`, …) are built from methods through a template thunk, not from free functions that cast `context`.
- **Standard:** C++20 for LuciRust code; vendored ggml stays C++17.
- Use `std::span` for array arguments instead of pointer + count. Ranges, views and concepts are allowed in host code; no ranges in CUDA/HIP kernel files.

## New engine (`new/`)

[`new/docs/architecture.md`](new/docs/architecture.md) is the target shape. Read it before working on Inkling2. **This file must not contradict it:** where the two differ, the architecture wins, and the difference is reported so that this file gets fixed.

- `new/` is a separate tree with Inkling2 as its first model. In the architecture, `old` means today's `server/`.
- **`new` never includes `old`, and `old` never includes `new`.** That covers `server/src/common/` too: Inkling2 does not use `common/`, and there is no common core for all models until all models are converted. Nothing is moved out of `server/`; code is written new.
- **Folders:** `new/luci/graph/` (the C++ wrapper over ggml, knows nothing about models), `new/luci/inkling2/` (model, decoder, GGUF loader), `new/luci/inkling2/ops/` (fused GPU operations), `new/tests/`. Unit tests sit next to the code: `tensor.cpp`, `tensor.test.cpp`.
- **Dependencies go one way:** `inkling2` → `ops` → `graph` → ggml. Includes are written from the root, `<luci/graph/tensor.h>`, without `../`. The CI check for this (`test_new_boundary.py`) comes with the first code in `new/`.
- **Only `graph/` and `ops/` see ggml.** Everything else uses `Tensor`, `Graph`, `CompiledGraph` and `Backend`.
- **Models are immutable after loading**, drafter models included. Changing state is in the `Workspace` or in the decoder.
- **Lifetimes.** The `Workspace` lives as long as the loaded model and owns the KV and the compiled graphs. A `Decoder` is one conversation and borrows the `Workspace`; one decoder at a time.
- **KV exists once.** Changing the decoder never allocates or copies KV. `LayerState` is a view into `KvStorage`.
- **A compiled graph outlives the conversation** and is destroyed before the KV it points at. Fixtures cannot see a needless rebuild: a test runs two conversations and counts builds, one per key.
- **Fused operations may cross class boundaries.** `Experts` may return an unfinished result that `LayerState` completes.
- Goal after that: a Rust host and a Rust port. Shape new code so that a class maps to a Rust type with the same ownership. `graph/` maps to the crate `luce-graph`.
- `server/` changes only when a task names it. An upstream fix is taken into `server/src/inkling2/` only after we hit the bug it fixes.
- `server/docs/refactor/inkling2_target_design.md` describes the old builders and the earlier in-place plan. Use it as a source of facts about the old code, not as a plan.

## Rules for the refactor

These apply to all code in `new/`, and to code in `server/` that a task restructures; code only touched in passing keeps its style.

- **Dependencies.** In `new/`: see New engine. In `server/`: entry points → `builder/` → models → `common/`. `common/`, `pflash/` and `placement/` know nothing about models: no architecture names, model headers or model structs, no dispatch by architecture. Model-specific code lives in the model's directory. `builder/` is the only place outside model directories that names architectures. Models never include each other.
- **Identifiers.** No `bool` parameters or data members and no string identifiers. Use namespace-scope `enum class`. External text (CLI, GGUF, JSON, env) is converted where it enters, through one mapping-table class per enum.
- **Object model.** Every function is a member of the class whose state it uses. The only exceptions are `main`, the C ABI and ggml callback thunks. No out-parameters. Objects are complete after construction. Behavioural variants are chosen in the constructor, not with an `if` on every call. If you need another object's field, the method belongs to that object.
- **Errors.** Fallible operations and factories return `std::optional<T>` (or `bool` with no result). The reason is an `Error` held by the object that did the work, read through `error()`, so a factory is a method of such an object. No exceptions for control flow.
- **Encapsulation.** All data members are private. No code reads or writes another class's data members; ggml struct fields are read only inside wrappers. No accessor returns a non-const reference or pointer to internal state.
- **ggml.** Refactor tasks do not modify ggml. Kernel and op changes are their own tasks and follow `VENDOR.md`. In `new/`, ggml is used only in `graph/` and `ops/`; in the rest of `new/`, `#include <ggml.h>` does not compile. In restructured `server/` code, ggml is used only inside wrapper classes.
- **Ownership.** Resources are released in destructors only. No cleanup functions or lambdas (`free_*`, `release_*`, `destroy_*`, `clear_*`), no cleanup calls on error paths, no readiness flags (`built`, `valid`, `initialized`, `loaded`, `active`). Use `std::span` for arrays.
- **Ratchets** (`server/` only)**.** `.github/ci/check_model_isolation.py` (model directories each file reaches through `#include`), `.github/ci/check_arch_names.py` (architecture names in `common/`, `pflash/`, `placement/`) and `.github/ci/check_encapsulation.py` (public data members, cleanup functions and calls, readiness flags; clang AST) keep per-file counts in a baseline JSON next to them. Counts only go down; a change that lowers one lowers its baseline in the same commit. Code moved to another file takes its baseline entries along: an entry may rise if the total of its directory under `server/src/` does not (`.github/ci/ratchet.py`, also used by `check_manual_frees.py`). A move is not a way to make room for new violations.
- **Standard checks for every PR.** All backends build; `check-cpu` is green; fingerprint fixtures and uploaded-value hashes are byte-identical unless the task says a graph changes; no ratchet goes up (for moved code see Ratchets); the function-length metric (`.github/ci/function_length.py`) is reported; clang-tidy is clean on changed lines.
- **Report format.** Every acceptance criterion as met or not met, with evidence. Ratchet deltas per file. Metric before and after. Skips, deviations and anything not verified.

## Graph fingerprint test

`new/tests/` gets its own copy of the fixtures. By default a graph from `new/` equals the old one byte for byte. A deliberate difference is listed in the spec (`spec/inkling2.md`) with its reason. For the old builders:

`inkling2_graph_fingerprint` (`server/test/unit/test_inkling2_graph_fingerprint.cpp`, see `server/test/README.md`) records the graphs the Inkling2 builders produce and compares them byte-for-byte with `server/test/fixtures/inkling2_fingerprint/`.

- A refactor must leave every fixture byte-identical. A fixture diff is a finding: stop and report the scenario and node, do not "fix" it with `--update`.
- `--update` only when the task says the graph is meant to change. Fixtures change in the same commit as the code that changes them, and the report says which fixtures changed and why.
- Never relax or remove a check to make a test pass.

## Agent process

- **GPU checks state the HIP graph setting.** Every GPU check says whether `GGML_HIP_GRAPHS` was on. Checks of `new/` run twice, in a build with `GGML_HIP_GRAPHS=ON`: normally and with `GGML_CUDA_DISABLE_GRAPHS=1`. Changes that touch graph caching, workspaces or graph capture are checked with graphs on and off.
- **Verify, don't infer.** Claims about runtime behaviour (which calls are reached, which path runs) need evidence from running code (gdb, logs, the test), not from grep.
- **Local runs:** this machine has two AMD GPUs; the build has no kernels for the integrated one. Run tests with `HIP_VISIBLE_DEVICES=0`. Compare local failures against `main` with `server/test/scripts/compare_check_cpu.sh` before attributing them to a change.
- **PR gating:** open a PR as a draft, and only after `check-cpu` is green locally. Never mark a PR ready yourself. If acceptance criteria are not met, do not open the PR: stop and report.
- **Reports go to the chat**, not into the PR description, in the report format under Rules for the refactor.
- **Stop instead of improvising** when the task is impossible as written, a limit would have to be broken, or a result contradicts the task. Describe the problem and the options.
- **Scope:** do what the task asks. Extra changes only when the user asks for them, in their own commit.

## Shared code in `server/`

- The Inkling2 work does not change shared types in `server/src/common/` (`StepGraph`, `common/kv/kv_cache.h`, `common/graph/`, …) and adds nothing there.
- A shared module takes ggml tensors and plain parameters, never a model's own structs, and has its own CPU unit test.
- `server/test/support` is shared test code.
