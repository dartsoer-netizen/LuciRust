# LuciRust

<project>

LuciRust forks Luce-Org/lucebox at 8dacf50. Keep upstream names for binaries, flags, paths, models, repositories and images. Use luci in new/.

| Read | For |
|---|---|
| [new/docs/architecture.md](new/docs/architecture.md) | invariants and code rules of new/. Read it before any work there. It takes precedence over this file; report conflicts. In it, `old` means today's server/ |
| [new/docs/status.md](new/docs/status.md) | what comes next, the open decisions, what exists |
| [complete.md](new/docs/complete.md), [decisions.md](new/docs/decisions.md), [speed.md](new/docs/speed.md) | what is done; why something was decided; measurements. Read them only when needed |
| [new/docs/testing.md](new/docs/testing.md) | which tests to run, when and how |
| [new/docs/spec/inkling2.md](new/docs/spec/inkling2.md) | what the old Inkling2 code does |
| [README.md](README.md) | supported models and hardware, launch commands, benchmarks |

</project>

<scope>

- Change only what the task requests. Put separately requested extras in their own commits.
- Change server/ only when explicitly requested. No code, kernels, helpers or tests cross between server/ and new/ in either direction, neither by include nor by copy. Read the old code only to learn what it does. Only two things were copied: ggml, as is, in new/deps/llama.cpp/, and the recorded graph fixtures.
- Do not settle an open decision of status.md without asking.
- If the task is impossible as written, requires breaking a limit or contradicts observed results, stop and report the problem and options.
- Verify runtime claims with tests, logs or a debugger. Source searches alone cannot establish which path ran.

</scope>

<decision_policy>
Before modifying code:
- Identify existing invariants and dependencies.
- Determine the affected execution paths.
- Evaluate direct and indirect consequences.
- Consider alternative approaches.
- Identify potential regressions.
- Verify assumptions against the codebase.

Do not begin implementation until the proposed
change is justified by collected evidence.

Reconsider the approach when new evidence
contradicts initial assumptions.
</decision_policy>

<agents>

- **Main session:** before any work on `new/`, read [new/docs/workflow.md](new/docs/workflow.md) and follow its cycle. You write no code: `coder` does. You edit documents and rules yourself.
- **Agents** (`coder`, `reader`, `tester`): your skill holds your part of the work. Do not read workflow.md. Do not commit, push, call gh or start other agents.

</agents>

<build_and_check>

```bash
git submodule update --init --recursive
cmake -S new -B new/build -DCMAKE_BUILD_TYPE=Release
cmake -S new -B new/build-hip -DCMAKE_BUILD_TYPE=Release -DLUCI_BACKEND=hip -DGGML_HIP_GRAPHS=ON

new/scripts/check.sh           # everything, about two minutes; the exit code is the verdict
new/scripts/check.sh --cpu     # without the GPU steps
```

- check.sh builds, runs CTest on the CPU and on the GPU with graph capture on and off, clang-tidy, the CI checks, cargo and the check of the exported symbols. Its last line names what it does not check. Report that too, and `GGML_HIP_GRAPHS` for every GPU check.
- While code is written, only the tests of the changed folder run; `check.sh` runs after every `coder`. The table is in testing.md, with the commands for one folder, a real model and Python.
- Load a real model once for each measurement: count the loads before you start.
- CUDA is built only for server/, in CI, by a run started by hand. new/ has no CUDA build yet.
- Limit Ruff formatting to scripts/, conftest.py, server/test/python/ and .github/ci/.

</build_and_check>

<tests>

- **Existing tests stay as they are.** Do not edit, move, rename or remove a test, a fixture or a check script. New work adds cases. Only the user decides on an exception.
- **Keep every test.** A check worth running once goes into the project in the same change and is registered, so that CTest, cargo, pytest or check.sh runs it. This also covers proofs that a test turns red, fault injection and checks of scripts. A throwaway test proves nothing. What cannot be automated is a script in the project with its command in the documentation.
- Search `tests/`, `new/tests/` and `luci/testing/` first and reuse what is there. What a second test needs goes into a shared helper.
- The first failed expectation ends the program with exit code 1. Expect the exact error text, never just any error. A new test must be seen to fail without the code it checks.
- Name the inputs of a test, and name an expected result after what it is (`fitted_ctx`). Write it as a literal with its calculation in a comment, or calculate it from the named inputs if it varies between runs. Never compute it with the code under test.
- Graph fingerprints and hashes of uploaded values stay equal byte for byte unless the task changes the graph. On an unexpected difference stop and report the scenario and the node. Use `--update` only for a requested change, commit the fixtures with the code and give the reason in the spec.

</tests>

<cpp_rules>

C++20. The code rules of architecture.md apply, and:

- **Lifetime.** Borrow by value or reference, `std::span` for array arguments. A comment at each borrowed member and return value names its owner. No manual `new`, no cleanup helpers or lambdas, no `shared_ptr`.
- **Encapsulation.** No `friend`, and no mutable reference or pointer to internals. If a class needs another's private part, change the design.
- **Functions.** An operation belongs to the class that owns its state. Only main, C ABI functions and ggml callback thunks are free functions. Group long argument lists into objects. No out-parameters. Build ggml callback tables from methods with template thunks.
- **Types.** `enum class` also instead of boolean fields and string identifiers. Parse external text at the boundary, with one mapping-table class for each enum.
- **Constants of a model** come from its GGUF file, never from the code. A missing key is an Error. Check kernel limits while loading. `graph/` holds no numbers of a model.
- **Bare numbers**, in tests too. Take the first case that fits:
  1. It follows from other values: calculate it from their names, such as `heads * head_width`.
  2. It selects a variant, state or position: use an `enum class`.
  3. Otherwise name it: `constexpr` with an explicit type, in the narrowest scope. The name says what it means, never its value (`graph_capacity`, not `eight`). Add the reason if the name does not give it. Equal numbers with different meanings get separate names.

  clang-tidy does not report small numbers such as 2 or 3: look for them yourself.
- **Indexes.** No literal index for elements of different meaning: named members or an `enum class`. A tensor dimension is an `Axis`. Kernel inputs and parameters get names in the class that builds the node.
- **Warnings** in our code are failures, in tests too: compiler, clang-tidy, cargo, clippy. Fix the code. No NOLINT, no cast to hide a number, no change of .clang-tidy.
- Design ownership so that it maps directly to Rust types. A shared model core waits until all models are converted.

</cpp_rules>

<rust_rules>

- All `unsafe` and the C declarations are in one module. Every `unsafe` block has a `// SAFETY:` comment. Handles are freed only in `Drop`.
- Express ownership with borrows and lifetimes, not with comments or run-time checks where the compiler can refuse.
- Everything fallible returns `Result`. No `unwrap`, `expect` or `panic!` outside tests.
- No external crate without asking.
- The rules on constants, indexes, encapsulation and short functions apply here too.

</rust_rules>

<commits_and_pull_requests>

- **Nothing goes to GitHub without the user's yes**: no push, no pull request, no comment. One push for each update of a pull request, because every push starts CI again.
- **Every commit is signed**, on every branch. Before a push, `git log --format='%h %G?' origin/<branch>..` must show `G` for each commit; otherwise do not push. Do not change how commits are made, signed or pushed without the user's yes.
- Use `type(scope): summary` with a lowercase scope. Types: feat fix refactor perf docs test bench build chore ci revert. Commit docs and build configuration separately.
- Each step is a commit that builds and passes its checks alone. Group related steps in one pull request.
- Always pass `-R dartsoer-netizen/LuciRust` to gh. Pull requests to main need a code-owner review.
- Open a pull request as a draft, after the checks of everything it touches have passed and all criteria are met. Otherwise stop and report. Never mark it ready.
- For performance work, measure before and after on the same hardware and verify that the output is equal. Disclose any loss of bit identity.
- Update RULES in .github/ci/ci_plan.py when you remove workflows or move paths.
- Report in chat only: each criterion as met or unmet with its evidence, what was skipped, deviations, what is not verified.

</commits_and_pull_requests>
