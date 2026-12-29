# LuciRust

LuciRust forks Luce-Org/lucebox at 8dacf50. Keep upstream names for binaries, flags, paths, models, repositories and images. Use luci in new/.
Read [README.md](README.md) for supported models and hardware, launch commands, benchmark figures and the documentation index.

## Scope

- Change only what the task requests. Put separately requested extras in their own commits.
- Change server/ only when explicitly requested. Never include code across the server/ and new/ boundary in either direction. Write new implementations without moving code out of server/.
- If the task is impossible as written, requires breaking a limit or contradicts observed results, stop and report the problem and options.
- Verify runtime claims with tests, logs or a debugger. Source searches alone cannot establish which path ran.

## Agents

- The main session orchestrates. It assigns tasks from new/docs/status.md, reviews and verifies every result, and is the only one that commits and pushes.
- Coding sessions run on Sonnet. All other agents, such as reading, documentation, checks and measurement runs, run on Haiku.
- Every coding session is followed by a tester agent on Haiku. It runs the full tests on CPU and GPU, clang-tidy against the base commit and the CI checks, and changes nothing. The coding agent fixes what it finds, then the tester runs again. The main session reviews the diff and the tester's logs before it commits.
- Save tokens. Run few agents at a time, keep their prompts short and start none that the current step does not need. When told to wait, stop running agents and start no new ones.
- Agents do not commit, push, call gh or start other agents.

## New engine (`new/`)

Read new/docs/architecture.md before Inkling2 work. It takes precedence over this file. Report conflicts. In it, `old` means today's server/.
Read [new/docs/status.md](new/docs/status.md) for what exists today and which decisions are open. Do not settle an open decision without asking. Update it when a part changes state.
Facts about the old Inkling2 code are in section 9 of [the old plan](server/docs/refactor/inkling2_target_design.md).

- Write all code in new/ from scratch. Never move or copy code from server/, including kernels, helpers and tests. Read the old code only to learn what it does. Only two things are copied: ggml, as is, in new/deps/llama.cpp/, and the recorded graph fixtures.
- Dependencies flow from app → c_api → inkling2 → ops → graph → ggml. Use root-relative includes such as `<luci/graph/tensor.h>`. Keep tests and their helpers in the `tests/` subfolder of the folder they test, as `*.test.cpp`.
- Use ggml only through our wrapper: only new/luci/graph/ may access it, model ops/ may not. Keep graph/ model-independent. Elsewhere use Tensor, Graph, CompiledGraph and Backend. Defer a shared model core until all models are converted.
- Keep loaded models and drafters immutable. Design ownership to map directly to Rust types.
- A Workspace lives as long as the loaded model. It owns KV storage and compiled graphs. Destroy graphs before their KV storage.
- One Decoder borrows the engine for one conversation at a time. Switching decoders never allocates or copies KV. LayerState views KvStorage.
- Test two conversations and assert one graph build per kept key. Graphs of partial prompt chunks are not kept. Fused operations may span classes.

## Existing engine (`server/`)

Read server/docs/ENGINE_COMPONENTS.md before serving changes. Treat server/docs/ARCHITECTURE.md, server/DEVELOPER.md and the old Inkling2 refactor plan as historical references.

- Dependencies flow from entry points through builder/ to models and then common/. Only builder/ may name architectures outside model directories. Models never include each other.
- Keep common/, pflash/ and placement/ free of model headers, types and architecture dispatch. Shared modules accept ggml tensors and plain parameters and need CPU unit tests. Shared test helpers belong in server/test/support/.
- Inkling2 work must leave server/src/common/ unchanged. Apply upstream Inkling2 fixes only after encountering the bug locally.
- CLI flags and set environment variables override launch profile defaults.

## C++ rules

Apply to all of new/ and new or restructured code in server/. Preserve the style of incidental edits. Use C++20 for LuciRust and C++17 for vendored ggml. Keep ranges out of CUDA/HIP kernel files.

- **Ownership.** Use RAII and ggml-cpp.h smart pointers. Release resources only in destructors, including graph arenas. No manual allocation with new, cleanup helpers, cleanup lambdas or error-path frees.
- **Borrowing.** Use values or references for project objects, std::span for array arguments and containers for retained elements. Raw pointers are allowed only for borrowed ggml handles inside wrappers at the ggml boundary, in new/ only in graph/, and for handles and arrays in the C interface luci/c_api/. Document the lifetime owner of each borrowed member and return value.
- **Construction.** Build fully usable objects. Select weights, kernels and behavioral variants in constructors. Do not select variants per call. No init(), readiness flags or required call sequences.
- **Encapsulation.** Keep all fields private, including parameter and result bundles. Never access another class's fields or expose mutable internal references or pointers. Read ggml fields only inside wrappers.
- **Functions.** Put each operation on the class owning its state. Only main, C ABI functions and ggml callback thunks may be free functions. Keep functions short and focused. Group long argument lists into objects. No out-parameters.
- **Types.** Use namespace-scope enum class instead of boolean parameters, boolean fields or string identifiers. Parse external text at the boundary with one mapping-table class per enum.
- **Constants.** In new/, read the sizes and constants of a model from its GGUF file, never write them in code. A missing key is an Error. Numbers that the kernels or the algorithm fix stay in the model's folder, each written once with a name and its reason. Check kernel limits while loading and return an Error. graph/ holds no numbers of a model.
- **Magic numbers.** In new/, tests too, handle a bare number by the first case that fits:
  1. It follows from other values: write the calculation from their names, such as `heads * head_width`.
  2. It selects a variant, state or position: use an enum class.
  3. Otherwise name it: `constexpr` with an explicit type. The name says what the number means, with its unit if it has one, never its value (`graph_capacity`, not `eight`). Add a comment if the name does not explain why this value.
  - Declare it in the narrowest scope that covers its uses. Share it through one header once a second file needs the same meaning. Equal numbers with different meanings get separate names.
  - In tests, name the inputs, and name an expected result after what it is (`fitted_ctx`). Write it as a literal with its calculation in a comment, or, if it varies between runs, calculate it from the named inputs. Never compute it with the code under test. Put lists of arbitrary data in one named `constexpr std::array`.
  - Do not hide a number behind a cast, NOLINT or a change of .clang-tidy.
- **Indexes.** Do not select elements of different meaning by a literal index. Use named members, or an enum class as in Config. Select a tensor dimension by Axis. Give kernel inputs and parameters names in the class that builds the node. Where ggml fixes the numbers, keep them in one named enum next to that kernel.
- **Errors.** In new/, fallible methods and factories return `Result<T>`, which holds either the value or an Error, and `Result<void>` for success alone. Objects do not store their last Error. Factories are static methods of the class they make. Use `std::optional` only where a missing value is normal, never as a parameter. In restructured server/ code, return `std::optional<T>` or bool and expose the Error through error(). No exceptions for control flow.
- **Warnings.** In new/, any warning in our code is a failure: from the compiler, clang-tidy, cargo or clippy, in tests too. Fix the code. Do not silence a warning or call it accepted. The copied ggml is not our code.
- **Tests.** In new/, tests fail first: the first failed expectation ends the program with exit code 1 and nothing after it runs. Expect the exact error text, never just any error. A new test must be seen to fail without the code it checks. Run CTest with `--stop-on-failure`.
- **Keep every test.** A check worth running once is worth keeping: put it into the project in the same change and register it, so that CTest, cargo, pytest or `new/scripts/check.sh` runs it. This also covers proofs that a test turns red, fault injection and checks of scripts. Throwaway tests in a scratchpad or inside a command do not count as proof. Before you write a test, search `tests/`, `new/tests/` and `luci/testing/` and extend or reuse what is there: cases, helpers, synthetic models, fixtures. What a second test needs moves to the shared helper. What cannot be automated, such as a run with a real model, is a script in the project with its command in the documentation. Remove a test only together with the behavior it checks, and say so.
- **Interfaces.** Introduce an interface with its second implementation. Allow one inheritance level for substitution only. Build ggml C callback tables from methods via template thunks.

Keep ggml changes out of refactors. For separate kernel or op tasks, follow server/deps/llama.cpp/VENDOR.md. Put public declarations in ggml/include, append new ops and keep model policy out of generic kernels.

## Rust rules

Apply to new/app/.

- Keep all `unsafe` and the C declarations in one module. Give every `unsafe` block a `// SAFETY:` comment. Free handles only in `Drop`.
- Express ownership with borrows and lifetimes, not with comments or run-time checks where the compiler can refuse.
- Return `Result` for everything fallible. No `unwrap`, `expect` or `panic!` outside tests.
- Add no external crate without asking. The rules on constants, indexes, encapsulation and short functions apply here too.
- Keep `cargo fmt --check` and `cargo clippy --all-targets -- -D warnings` clean.

## Build and test

```bash
git submodule update --init --recursive

# AMD
cmake -S server -B server/build-hip -DCMAKE_BUILD_TYPE=Release \
  -DLUCE_GPU_BACKEND=hip -DLUCE_HIP_ARCHITECTURES="gfx1201;gfx1151"
cmake --build server/build-hip --target luce_server -j"$(nproc)"

# NVIDIA development build
cmake -S server -B server/build -DCMAKE_BUILD_TYPE=Release \
  -DCMAKE_CUDA_ARCHITECTURES=86 -DLUCE_ENABLE_BSA=OFF -DLUCE_FA_ALL_QUANTS=OFF
cmake --build server/build --target luce_server -j

make sync
make lint
# Optional local setup: make install-hooks
bash scripts/check_uv_workspace.sh
uv run pytest -q -m "not server and not model and not slow"
# Integration test against a running server
uv run pytest server/test/python/test_server_integration.py --base-url http://localhost:8080
# Alternatively, use --launch path/to/model.gguf instead of --base-url

# Use server/build instead of server/build-hip for a CUDA build
cmake --build server/build-hip --target check-cpu
ctest --test-dir server/build-hip -R inkling2_graph_fingerprint --output-on-failure
```

- Use the configured build directory. Enable -DGGML_HIP_GRAPHS=ON for Flash-Next, LuceLoop and LuceQwen4. Verify device order with luce_server --list-devices. Profiles expect R9700 at hip:0 and iGPU at hip:1. For local builds lacking iGPU kernels, use HIP_VISIBLE_DEVICES=0 after confirming the order.
- Run GPU and model tests manually. Report GGML_HIP_GRAPHS for every GPU check. Test new/ with a graphs-enabled build twice, normally and with GGML_CUDA_DISABLE_GRAPHS=1. Test graph caching, workspace and capture changes with graphs on and off.
- Limit Ruff formatting to scripts/, conftest.py, server/test/python/ and .github/ci/.
- Register CPU-safe C++ tests in _luce_cpu_ctest_names or _luce_cpu_cppunit_targets in server/CMakeLists.txt. CTest names may differ from targets. Exit 77 means skipped. Compare local failures against main with server/test/scripts/compare_check_cpu.sh before assigning blame.

## Regression checks

- Preserve graph fingerprints and uploaded-value hashes byte for byte unless the task explicitly changes the graph. Keep independent fixtures in new/tests/ matching server/test/fixtures/inkling2_fingerprint/ by default. Document deliberate differences and reasons in new/docs/spec/inkling2.md.
- On unexpected fixture differences, stop and report the scenario and node. Use --update only for requested graph changes. Commit fixtures with the code and explain each change. Never weaken or remove checks to pass tests.
- In server/, track model isolation, architecture names, encapsulation and manual frees with the checks in .github/ci/. Lower per-file JSON baselines in the same commit as improvements. Move entries with moved code only if the corresponding directory total under server/src/ does not increase. Never use moves to introduce violations.

## Commits and pull requests

- Always pass -R dartsoer-netizen/LuciRust to gh. PRs to main require code-owner review and verified signatures. Sign with a GitHub-registered key or use GitHub’s GraphQL createCommitOnBranch.
- Group related steps in one PR. Each step gets a commit that builds and passes check-cpu independently. Commit docs and build configuration separately.
- Use type(scope): summary with lowercase scope. Allowed types are feat fix refactor perf docs test bench build chore ci revert.
- Prefer CLI flags or defaults. Document new `LUCE_*` and `GGML_*` variables in server/docs/ENVIRONMENT.md. Include remove-by: YYYY-MM-DD for KILL SWITCH and BURN-IN entries.
- Update RULES in .github/ci/ci_plan.py when removing workflows or moving paths.
- For every PR, build all backends, run regression checks and keep changed lines clean under clang-tidy. For performance work, benchmark before and after on identical hardware and verify output parity. Disclose any loss of bit identity in replacement kernels.
- Open a draft PR only after local check-cpu passes and all acceptance criteria are met. Otherwise stop and report. Never mark a PR ready.
- Report in chat only. Include each criterion as met or unmet with evidence, per-file baseline deltas, before/after .github/ci/function_length.py metrics, skips, deviations and unverified results.