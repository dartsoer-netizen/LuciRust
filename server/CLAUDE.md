# The existing engine

These rules add to those of the repository. Change server/ only when explicitly requested.

Read [docs/ENGINE_COMPONENTS.md](docs/ENGINE_COMPONENTS.md) before serving changes. [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md), [DEVELOPER.md](DEVELOPER.md) and [the old Inkling2 plan](docs/refactor/inkling2_target_design.md) are historical; section 9 of the plan holds facts about the old Inkling2 code.

## Structure

- Dependencies flow from entry points through builder/ to models and then common/. Only builder/ may name architectures outside model directories. Models never include each other.
- Keep common/, pflash/ and placement/ free of model headers, types and architecture dispatch. Shared modules accept ggml tensors and plain parameters and need CPU unit tests. Shared test helpers belong in test/support/.
- Inkling2 work leaves src/common/ unchanged. Apply upstream Inkling2 fixes only after encountering the bug locally.
- CLI flags and set environment variables override launch profile defaults. Prefer flags or defaults to new variables. Document new `LUCE_*` and `GGML_*` variables in [docs/ENVIRONMENT.md](docs/ENVIRONMENT.md), with remove-by: YYYY-MM-DD for KILL SWITCH and BURN-IN entries.

## C++ rules

They apply to new and restructured code. Preserve the style of incidental edits. C++20, and C++17 for vendored ggml. Keep ranges out of CUDA/HIP kernel files.

- **Ownership.** RAII and the smart pointers of ggml-cpp.h. Release resources only in destructors, graph arenas included. No manual `new`, cleanup helpers, cleanup lambdas or error-path frees.
- **Borrowing.** Values or references for project objects, `std::span` for array arguments. Raw pointers only for borrowed ggml handles inside wrappers. Name the owner of each borrowed member and return value in a comment.
- **Construction.** Fully usable objects. Select weights, kernels and variants in constructors, not per call. No init(), readiness flags or required call sequences.
- **Encapsulation.** All fields private, in parameter and result bundles too. Read ggml fields only inside wrappers.
- **Errors.** Return `std::optional<T>` or bool and expose the Error through error(). No exceptions for control flow.
- **Functions, types, interfaces.** As in new/: operations on the class that owns the state, short functions, no out-parameters, `enum class` instead of bool or strings, an interface with its second implementation, one level of inheritance.
- **ggml.** Keep its changes out of refactors. For a kernel or op task follow [deps/llama.cpp/VENDOR.md](deps/llama.cpp/VENDOR.md): public declarations in ggml/include, new ops appended, no model policy in generic kernels.

## Build and test

```bash
# AMD
cmake -S server -B server/build-hip -DCMAKE_BUILD_TYPE=Release \
  -DLUCE_GPU_BACKEND=hip -DLUCE_HIP_ARCHITECTURES="gfx1201;gfx1151"
cmake --build server/build-hip --target luce_server -j"$(nproc)"

# NVIDIA
cmake -S server -B server/build -DCMAKE_BUILD_TYPE=Release \
  -DCMAKE_CUDA_ARCHITECTURES=86 -DLUCE_ENABLE_BSA=OFF -DLUCE_FA_ALL_QUANTS=OFF
cmake --build server/build --target luce_server -j

cmake --build server/build-hip --target check-cpu
ctest --test-dir server/build-hip -R inkling2_graph_fingerprint --output-on-failure

make sync
bash scripts/check_uv_workspace.sh
# against a running server; or --launch path/to/model.gguf instead of --base-url
uv run pytest server/test/python/test_server_integration.py --base-url http://localhost:8080
```

- Use the configured build directory. Flash-Next, LuceLoop and LuceQwen4 need `-DGGML_HIP_GRAPHS=ON`.
- Verify the device order with luce_server --list-devices. Profiles expect R9700 at hip:0 and the iGPU at hip:1. For a build without iGPU kernels use HIP_VISIBLE_DEVICES=0 after confirming the order.
- Run GPU and model tests by hand and report GGML_HIP_GRAPHS. Test changes of graph caching, workspace and capture with graphs on and off.
- Register CPU-safe C++ tests in _luce_cpu_ctest_names or _luce_cpu_cppunit_targets in CMakeLists.txt. CTest names may differ from targets. Exit 77 means skipped.
- Compare local failures against main with test/scripts/compare_check_cpu.sh before assigning blame.

## Before a pull request

- Every commit passes check-cpu alone. Build all backends and keep the changed lines clean under clang-tidy.
- The checks in .github/ci/ track model isolation, architecture names and encapsulation. CI runs them only for new/; start them yourself. Lower their per-file JSON baselines in the same commit as the improvement. Move entries with moved code only if the total of that directory under src/ does not increase. Never use moves to introduce violations.
- Report the baseline deltas per file and the metrics of .github/ci/function_length.py before and after.
