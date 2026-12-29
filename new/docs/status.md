# Status

What exists in `new/` today. [`architecture.md`](architecture.md) shows the target shape. Update this page in the commit that changes a row.

State on 2026-12-29: documentation, the vendored ggml, `graph/` on the CPU and on the GPU, the weights of the Inkling2 model, its KV storage and graph cache, the target graph of one stream, for decoding and prefill, `fused` and `mixed`, `LinearDecoder` with chunked prefill, the graphs of the first and last layers of a wavefront prefill, the C interface and the Rust program.

`old` in the architecture means today's `server/`. There is no `old/` folder.

Everything in `new/` is written from scratch. No code is moved or copied from `server/`; it stays as it is and is only read for facts. Two things are copied: ggml, and the recorded graph fixtures.

## Parts

| Part | Contents | State |
|---|---|---|
| `new/deps/llama.cpp/` | vendored ggml, copied as is | built by `new/CMakeLists.txt` for the CPU, or with `-DLUCI_BACKEND=hip` for HIP |
| `new/hip_compat/` | two small headers the copied ggml needs for HIP | used by the HIP build |
| `new/luci/graph/` | `Tensor`, `Graph`, `CompiledGraph`, `Backend`, `Error`, `Result`, `Recorder`, `WeightFile`, `TensorSet`, `StateSet`, `TensorSpec`, `PersistentTensor`, `CustomNode`, and in `ggml/` the wrappers of ggml objects | all of them, on the CPU and the GPU |
| `new/luci/inkling2/ops/` | fused GPU operations | the kernels of the target graph at any token count and of the candidates graph, made by `Tensor` and `CustomNode`, without ggml; a test compares the kernel numbers |
| `new/luci/inkling2/`, model | `Inkling2Model`, `LoopSchedule`, `Layer`, `InputMix`, `Attention`, `Experts`, `ExpertBank`, `Head`, GGUF loader | weights and what is chosen at load, one GPU. `TargetGraph` builds the target graph for one stream with logits of the last token, over joined or separate weights; the kernels that depend on the token count are chosen when the graph is built; verification and several streams are refused. `TopCandidatesGraph` builds the second graph of a sampled step; `GraphCache` does not keep it, and nothing picks a token from it (decision 3). `FirstLayersGraph` and `LastLayersGraph` build those of one chunk of a wavefront prefill, cut by `WavefrontLayout`; no prefill runs them yet and they never ran on a GPU. `TargetGraph` and `TopCandidatesGraph` run on the GPU with a synthetic model; tokens of a real model are not checked (task 10b). A real file loads on the GPU; `luci_load_check` repeats it by hand |
| `new/luci/inkling2/`, state | `Engine`, `LoadedModel`, `Workspace`, `KvStorage`, `GraphCache`, `Stream`, `LayerState`, `LinearState`, `TreeState` | `Engine`, `LoadedModel` (no drafter), `Workspace`, `KvStorage` (plain sequence, one GPU, no drafter), `GraphCache` (key of a target step; only the graphs of one token and of a full chunk are kept), `Stream` (one, without its own state), `LinearState` and `ChunkBuffers` (what one chunk of a wavefront leaves on the device; `Workspace` does not own any yet) exist. `LayerState` becomes an interface with `TreeState` |
| `new/luci/inkling2/`, generation | `Decoder`, `LinearDecoder`, `TreeDecoder`, `Prefill`, `Draft`, `TwoDsdDraft` | `LinearDecoder` (one conversation, greedy, no drafter) and `Prefill` (chunks of one stream) exist, without interfaces. Run on the GPU with the synthetic model; tokens of a real model are not checked (task 10b). On that model the greedy token depends on how a prompt is cut. Two causes: past the sliding window, a cut that is not a multiple of 128 tokens changes the order of the sums in the attention kernel (rounding, which the synthetic weights amplify: one ULP in the weights does the same); and steps of at most 16 tokens use other kernels, whose results differ by about 1e-3 to 1e-2 in the first layer. Neither kernel is compared with a reference, so task 10b compares tokens with the drafter off, the same chunk size on both sides (`old` takes 1024 by default here) and prompts shorter than two chunks: from two chunks on `old` runs the wavefront, which is task 12 |
| `new/luci/c_api/` | `luci.h`, `libluci` | open a model, start a conversation, prefill, decode, position, errors as text; only `luci_*` are exported. K and V are `q8_0` and `max_ctx` is taken as given; `max_chunk` and the device have no default |
| `new/app/` | the program `luci` (Rust), see `src/args.rs` for its command line | token ids in, token ids and speed out. Gives the tokens of `LinearDecoder` on the synthetic model on the GPU; no real model was run (task 10b) |
| `new/tests/` | fixture copies, `gguf_writer/`, `inkling2_graphs/`, `inkling2_synthetic/` | the 32 scenarios are copied to `fixtures/`; graph by graph comparison; writer of the synthetic target model (no drafter files). The target graphs of the 10 `decode_*` and `prefill_*` scenarios are compared byte for byte, uploads included, with the candidates graph of `decode_t1_top_cands`; the graphs of the first and last layers in the 8 `wavefront_*` scenarios too; no core graph of a wavefront, no DSpark graph and no other scenario |
| `new/docs/spec/inkling2.md` | what the model must compute, deliberate graph differences | written (with `inkling2-2dsd.md`); open: its "Not verified" list, mainly no GPU check of kernel formulas or fused rounding |
| `.github/ci/test_new_boundary.py` | include rules between `new/` and `server/`, and who may include ggml | written; the rules are in `check_new_boundary.py`, also that only `c_api/` includes `c_api/` and it includes no wrapper of `graph/ggml/` |
| Build | CMake files for `new/` | CPU build and tests; CI job `build-new`, with `cargo fmt`, clippy and the cargo tests. CTest runs the cargo tests, `-DLUCI_APP_TESTS=OFF` leaves them out. HIP build and GPU tests by hand only |

The checks in `.github/ci/` for encapsulation, manual frees, model isolation and architecture names scan `server/src/` only. Nothing checks these rules in `new/` yet.

## Known limits

Running out of host memory inside a HIP call ends the process, because ggml aborts.

## Open decisions

Do not pick an answer in passing. Ask first.

1. **How the new engine is run.** Decided on 2026-12-29: a separate program in `new/`, written in Rust. `luce_server` does not call the new engine. It uses the engine through a small C interface; see The program in `architecture.md`.
2. **Snapshots.** The architecture says "a copy of `KvStorage` up to a position". Convolution state and sliding-window KV exist only for the current position, so a snapshot can only be taken there. The old engine refuses snapshots while the tree is active. Should `new` allow them?
3. **Sampling.** The architecture names no class that picks the next token. The old engine samples from candidates the graph extracts on the GPU. Greedy is enough up to task 10b; decide before task 11, where drafted tokens are accepted or rejected.
4. **More recorded graphs.** Two modes have no fixtures: decoding without a drafter (all linear scenarios were recorded with `capture_taps=true`) and two GPUs. Recording them means adding scenarios to the test in `server/`. Without them, tasks 10b and 15 can only compare tokens.
5. **Equal tokens with a drafter.** In the reference run the old engine's own DSpark gave the tokens of plain decoding for 2 of 6 prompts, and two equal runs could differ. Plain decoding was the same in every run. So "greedy tokens do not change" cannot be the test for task 11; choose another before it.

## Decided

- **ggml is copied into `new/` as is** (2026-12-29). `new/deps/llama.cpp/` holds `ggml/`, `LICENSE` and `VENDOR.md`, byte for byte as in `server/deps/llama.cpp/` (last ggml change there: `c1250339`). `new/` builds against its own copy. It also holds the kernels of the Inkling2 fused operations (`ggml-cuda/inkling2-ops.cu`); `ops/` calls them through ggml. The two copies do not follow each other: a fix in one has to be taken into the other on purpose.
- **Step times live outside the `Workspace`** (2026-12-29), so they survive parking, as in the old engine.
- **The drafter sees every step, prefill included** (2026-12-29). Its context KV, the convolution ring and the tree node features are part of `KvStorage`.
- **2DSD is deferred** (2026-12-29), tasks 13 and 14. In the reference run it gave 27–48 tok/s, plain decoding 72–92 and DSpark 63–113 (gfx1201, IQ3_S, six prompts). The architecture keeps its place for it. No code for the tree is written until then.

## Tasks

Draft, derived from [`architecture.md`](architecture.md). Every task includes its unit tests. "Scenarios" are the recorded graphs in `server/test/fixtures/inkling2_fingerprint/`: 32 in total, 20 `fused` and 12 `mixed`. Each belongs to one task.

| # | Task | After | Done when |
|---|---|---|---|
| 1 | Done. First code: `Error`, `Backend`, `Tensor`, `Graph` in `graph/`, with the CMake file that builds them and their tests, `test_new_boundary.py` and a CI job | | a small graph computes the right numbers on the CPU; CI rejects an include across the trees and a `../`; `#include <ggml.h>` compiles only in `graph/` |
| 2 | Done. `graph/`: `CompiledGraph`, on the CPU and on the GPU | 1 | one compiled graph runs many times without a rebuild; on the GPU the numbers are the same with HIP graph capture on and off, and a log shows that capture ran |
| 3 | Done. Reference run of the old engine, built with `GGML_HIP_GRAPHS=ON`: `new/tests/reference/inkling2/`, made by `scripts/inkling2_reference.py` | | prompts, greedy token ids and speed are saved for no drafter, DSpark and 2DSD |
| 4 | Done. `spec/inkling2.md` | | every fact names its source; unverified ones are marked |
| 5 | Done. Fixture copy, graph recorder, synthetic model for tests | 1 | the recorder writes the fixture format; graphs are compared one by one; a changed graph fails the comparison |
| 6 | Done. `Inkling2Model`, `LoopSchedule`, GGUF loader | 1, 4 | the synthetic model and a real file load; the schedule gives 48 states, and one pass without a loop; the 60 states of the tree come with task 13 |
| 7 | Done. `Engine`, `Workspace`, `KvStorage`, `GraphCache`, `LinearState` | 2, 6 | graphs are destroyed before the KV, the model and the device; a repeated key does not build again; every key field changed on its own builds a new graph |
| 8 | Done. `Layer` with its parts, `Head`, the `ops/` they need. Start with `decode_t1` `fused`, then the other token counts, then `mixed` | 5, 7 | the target graph matches in 10 scenarios: `decode_*`, `prefill_*` |
| 9 | Done. `LinearDecoder` with chunked prefill | 8 | two conversations build one graph per kept key |
| 10a | Done. C interface `luci/c_api/` and the Rust program `app/` | 9 | on the synthetic model the program gives the tokens of `LinearDecoder`; errors arrive as text |
| 10b | First run of a real model on the GPU, without a drafter | 3, 10a | greedy tokens equal the old engine's; speed is compared by the rule below |
| 12 | `WavefrontPrefill` | 10b | In five parts, see below. The target graphs of 8 scenarios match: `wavefront_*`; the scenarios match completely from task 11 on. Prefill speed is compared. The kind of prefill is chosen per prompt |
| 11 | `DSparkDraft`: its loader, its context KV, drafting and verification | 12, decisions 3 and 5 | 21 scenarios match completely: the 10 from task 8, the 8 from task 12, `verify_*`, `dspark_*`. Tokens are judged by decision 5; speed is compared. The graphs of the verification widths (up to 8 tokens, the width changes from step to step, spec 6.3) are kept, and a test counts the builds |
| 13 | **Deferred.** 2DSD, prefill: its loader, its context KV, `TreeState` | 11 | 6 scenarios match: `2dsd_prefill_*` || 14 | **Deferred.** 2DSD, generation: `TreeDecoder`, `TwoDsdDraft` | 13 | 5 scenarios match: `2dsd_advance_*`, `2dsd_commit_*`, `2dsd_draft_*`, `2dsd_prefix_*`. Changing the decoder allocates and copies no KV; speed is compared |
| 15 | Second GPU: the second `ExpertBank` | 10b | greedy tokens equal the old engine's on two GPUs |
| 16 | Snapshots and parking | 12, decision 2 | a restored conversation continues with the same tokens; the step times survive parking |

Tasks 1, 3 and 4 depend on nothing and can start in any order.

**The parts of task 12.**

| Part | Contents | State |
|---|---|---|
| 1 | The graphs of the first and the last layers | Done: equal to the recorded target graphs, uploads included, in the 8 `wavefront_*` scenarios; not run on a GPU |
| 2 | The graph of the core for 1 to 3 streams. `NamedByCore` in wavefront_graphs.test.cpp goes away then: it gives four buffers the recorded names that the core graph will give them, so these names are not checked until then | open |
| 3 | The order of the steps | open |
| 4 | The choice of the prefill per prompt | open |
| 5 | A run with a real model | open |

**Why the wavefront comes before DSpark.** The user decided so on 2026-12-29. Every `decode_*`, `prefill_*` and `wavefront_*` scenario also holds the graphs that write the DSpark context KV. Tasks 8 and 12 therefore compare only the target graphs, and these scenarios match completely from task 11 on. For 2DSD the order is the other way: its prefill graphs already use drafter weights, so its loader comes first.

**Interfaces appear with their second implementation.** Until then there is one plain class: `Prefill` becomes an interface in task 12, `Draft` in 11, `LayerState` in 13, `Decoder` in 14.

**What the CPU can check.** The Inkling2 fused operations run only on CUDA and HIP; the CPU backend aborts on them. On the CPU we compare graphs. The model's numbers are first checked in task 10b.

**What this machine can check.** It has one large GPU (gfx1201) and an integrated one (gfx1036). Task 15 can check tokens here, but not a useful speed.

**Task 10 needs no tokenizer:** prompts can be given as token ids.

## Speed

There are no benchmarks of `new/` yet. A byte-identical graph does not prove equal speed: fixtures cannot see a needless rebuild.

**Rule.** The new engine is compared with the old one on the same machine, with the same model file and the same prompts. Prefill and decode are reported separately, with HIP graphs on and off, from builds with `GGML_HIP_GRAPHS=ON`.

**Baseline.** The figures for the old engine are in the [root README](../../README.md#one-chip-or-another-card), measured at `e26cda48` with [`scripts/bench_inkling2_mini.py`](../../scripts/bench_inkling2_mini.py). Measure the old engine again next to the new one; do not compare against the README figures.

Missing:

- **Drafters.** The script always passes `--no-draft`, so DSpark and 2DSD are not measured. Task 3 needs this.
- **Two GPUs.** The script uses `hip:0` only.
- **A way to run it on `new/`.** The script starts `luce_server`. Whether it fits depends on open decision 1.

### A real model

`new/scripts/real_model.py` runs `luci` on a real model on the GPU, without a drafter. It needs a build with `GGML_HIP_GRAPHS=ON` and a free card:

```bash
new/scripts/real_model.py --model Inkling-2-Mini-GSQ-RCO-IQ3_S.gguf --graphs on   # then --graphs off
new/scripts/real_model.py --model Inkling-2-Mini-GSQ-RCO-IQ3_S.gguf --graphs on --prompt-tokens 16384
```

It compares the tokens with `new/tests/reference/inkling2/` for the saved prompts shorter than two chunks, prints prefill and decode speed beside the saved ones, and fails if sysfs shows no load on the card. The long prompt repeats a saved one and measures speed only. A speed difference is not judged, and the saved numbers do not replace a new run of the old engine (the rule above). CTest runs `new/scripts/tests/real_model.test.py` on the CPU.

With `speed` as the first argument it times prompts of several lengths, each repeated, in one process of `luci` (one model load), after a warm-up prompt of one chunk whose times are printed apart. It needs `luci` built in the folder that `--luci` names, and compares no tokens:

```bash
new/scripts/real_model.py speed --model Inkling-2-Mini-GSQ-RCO-IQ3_S.gguf   # --lengths, --repeats, --output-tokens, --graphs off, --json
# The default lengths are 69, 502, 1024 and 2048. The long one, 16384, only when asked for:
new/scripts/real_model.py speed --model Inkling-2-Mini-GSQ-RCO-IQ3_S.gguf --lengths 16384
```

It prints for every repeat the prompt time, the first decode step and the time of a later token, and the median of each, marking a value above 1.5 times the median. CTest runs `new/scripts/tests/real_model_speed.test.py`.

Measured on 2026-12-29: RX 9070 XT, HIP graphs on, chunk 1024, context 16449, 3 repeats, 65 output tokens, debug build of `app/` against `build-hip`. Medians:

| prompt tokens | prompt s | first decode step ms | later token ms |
|---|---|---|---|
| 69 | 0.114 | 11.1 | 10.90 |
| 502 | 0.222 | 11.4 | 11.16 |
| 1024 | 0.346 | 11.8 | 11.52 |
| 2048 | 0.698 | 11.8 | 11.68 |
| 16384 | 6.009 | 12.6 | 12.44 |

Wall 43.7 s, load 6.2 s, peak video memory 13125 MiB. Single repeats still differ widely (69 tokens: 0.093 to 0.322 s).

## Facts about the old code

Section 9 of the [old Inkling2 plan](../../server/docs/refactor/inkling2_target_design.md) lists what the old engine does that `new/` has to cover, with links to the code. The plan itself is superseded.
