# Status

What exists in `new/` and what comes next, on 2026-12-29. Update it in the commit that changes a state; what is finished moves to complete.md.

[architecture.md](architecture.md) shows the target shape, in which `old` means today's `server/`. Why something was decided: [decisions.md](decisions.md). Speed: [speed.md](speed.md). What is done: [complete.md](complete.md).

## Next

**Task 12, part 2:** the graph of the core of a wavefront prefill, for 1 to 3 streams.

## Tasks

What each one is for:

- **10b, the same answers as the old engine.** Run a real model and compare its tokens with the saved ones of the old engine. Until then only a small synthetic model shows that the new engine computes correctly.
- **12, long prompts faster.** The old engine reads a prompt of two chunks or more (2048 tokens by default) with several chunks in flight at once, the wavefront. The new one still reads chunk after chunk.
- **11, faster answers with a drafter.** A small model, DSpark, proposes several tokens and the large one checks them in one step. How much it gains depends on the prompt.
- **15, two GPUs.** Put a part of the model on a second card, for models that do not fit on one.
- **16, pause a conversation.** Save its state, free the memory of the card, and continue later without reading the prompt again.
- **13 and 14, a second drafter, 2DSD.** Deferred: in the reference run it was slower than no drafter.

How each one is judged, in this order:

| # | Task | After | Done when |
|---|---|---|---|
| 10b | First run of a real model on the GPU, without a drafter | 3, 10a | greedy tokens equal the old engine's; speed is compared |
| 12 | `WavefrontPrefill`, in five parts | 10b | the target graphs of the 8 `wavefront_*` scenarios match; the prefill is chosen per prompt; its speed is compared |
| 11 | `DSparkDraft`: loader, context KV, drafting, verification | 12, decisions 3 and 5 | 21 scenarios match completely: the 10 `decode_*` and `prefill_*`, the 8 `wavefront_*`, `verify_*`, `dspark_*`. Tokens are judged by decision 5, speed is compared. The graphs of the verification widths (up to 8 tokens, spec 6.3) are kept, and a test counts the builds |
| 15 | Second GPU: the second `ExpertBank` | 10b | greedy tokens equal the old engine's on two GPUs |
| 16 | Snapshots and parking | 12, decision 2 | a restored conversation continues with the same tokens; the step times survive parking |
| 13 | **Deferred.** 2DSD, prefill: loader, context KV, `TreeState` | 11 | 6 scenarios match: `2dsd_prefill_*` |
| 14 | **Deferred.** 2DSD, generation: `TreeDecoder`, `TwoDsdDraft` | 13 | 5 scenarios match: `2dsd_advance_*`, `2dsd_commit_*`, `2dsd_draft_*`, `2dsd_prefix_*`. Changing the decoder allocates and copies no KV; speed is compared |

Scenarios are the 32 recorded graphs in `new/tests/fixtures/inkling2_fingerprint/`. Each belongs to one task.

**The open parts of task 12**

| Part | Contents |
|---|---|
| 2 | The graph of the core for 1 to 3 streams. `NamedByCore` in `wavefront_graphs.test.cpp` goes away then: it stands in for four buffer names, which are not checked until then |
| 3 | The order of the steps |
| 4 | The choice of the prefill per prompt |
| 5 | A run with a real model |

## Open decisions

Do not pick an answer in passing. Ask first. Decision 1 is made, see [decisions.md](decisions.md).

2. **Snapshots.** They can only be taken at the current position, because convolution state and sliding-window KV exist only there. The old engine refuses them while the tree is active. Should `new` allow them?
3. **Sampling.** No class picks the next token. The old engine samples from candidates that the graph extracts on the GPU. Greedy is enough up to task 10b; decide before task 11.
4. **More recorded graphs.** Decoding without a drafter and two GPUs have no fixtures. Recording them means adding scenarios to the test in `server/`. Without them tasks 10b and 15 can only compare tokens.
5. **Equal tokens with a drafter.** In the reference run the old DSpark gave the tokens of plain decoding for 2 of 6 prompts, and two equal runs could differ. So "greedy tokens do not change" cannot be the test for task 11; choose another before it.

## Parts

| Part | Exists | Missing |
|---|---|---|
| `luci/graph/` | the whole wrapper, on the CPU and the GPU | |
| `luci/inkling2/ops/` | the kernels of the target graph at any token count and of the candidates graph | those of the drafters |
| `luci/inkling2/`, model | GGUF loader, all weights on one GPU, `TargetGraph` for one stream, `TopCandidatesGraph`, `FirstLayersGraph`, `LastLayersGraph` | several streams, verification, second GPU |
| `luci/inkling2/`, state | `Engine`, `LoadedModel`, `Workspace`, `KvStorage`, `GraphCache`, `LinearState`, `ChunkBuffers` | drafter, `TreeState`; no `Workspace` owns `ChunkBuffers` yet |
| `luci/inkling2/`, generation | `LinearDecoder` (greedy, one conversation), `Prefill` (chunks of one stream; `old` takes 1024 tokens by default) | wavefront, drafters, sampling |
| `luci/c_api/` | open a model, start a conversation, prefill, decode, position, errors as text | |
| `app/` | the program `luci`: token ids in, token ids and speed out | tokenizer |
| `tests/` | fixtures, synthetic target model, comparison graph by graph: `decode_*` and `prefill_*` complete for the target graph, `wavefront_*` for the first and last layers | core graphs, drafter files, the other scenarios |
| `docs/spec/` | `inkling2.md`, `inkling2-2dsd.md` | the "Not verified" list, mainly GPU checks of kernel formulas and fused rounding |
| Build and CI | CPU and HIP build; CI builds the CPU, runs CTest, `cargo fmt`, clippy and clang-tidy, and checks the includes, the architecture names, the isolation of models and the environment variables, and builds the library with HIP on Windows | CUDA |

## Known limits

- Running out of host memory inside a HIP call ends the process, because ggml aborts.
- The fused operations run only on CUDA and HIP. On the CPU only their graphs can be compared.
- Task 15 can check tokens on a machine with one large and one integrated GPU, but not a useful speed.
