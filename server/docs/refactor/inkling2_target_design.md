# Inkling2 graph builders: target decomposition

> **Superseded as a plan.** Inkling2 is written new in `new/`, as [`new/docs/architecture.md`](../../../new/docs/architecture.md) describes. The steps, module placement and contracts below are not followed. The inventory of the old code (§1, §4) and the findings (§9) stay useful as facts.

Design for refactor steps 6–9, at [main 332c8c2](https://github.com/dartsoer-netizen/LuciRust/tree/332c8c276aacdb88dcdda3b8224295432946318c/server/src). Paths are relative to `server/src/`, and every `file:line` link opens that commit. Nothing here is implemented yet.

**Main criterion.** Generic machinery goes into `common/` only when another backend would use it. Every admitted module names that backend, the code it would replace, and a sketch of the call site (§2). Everything else stays in `inkling2/` (§3).

**Inputs.**
- The block survey [`shared_blocks_survey.md`](shared_blocks_survey.md) lands with this document. It covers layer math (norms, RoPE, FFN, attention, MoE). This document covers the machinery around that math, plus the two blocks the survey recommends starting with: RmsNorm and Linear (§2.7, §2.8).
- The plan of record is kept outside the repository; §5 uses its step names.

## Contents

1. Generic machinery inventory
2. Shared modules: header sketches
3. Inkling2-specific modules: header sketches
4. Target shape of each function in scope
5. Implementation order
6. Adoption plan for other backends
7. Decisions and open points
8. Data and blocks contract
9. Findings about the old code

## 1. Generic machinery inventory

The columns are: what the machinery is; where Inkling2 has it; where other code has the same thing; how that code differs; how it overlaps with existing shared code; and the verdict. A row marked **common** has its header sketch in §2. A row marked **inkling2** has its sketch in §3.

| Machinery | Inkling2 (copies) | Same thing elsewhere | Difference | Overlap with existing shared code | Verdict |
|---|---|---|---|---|---|
| **Chunk plan**: split `[pos0, pos0+n)` into `{off, len, pos}` | [inkling2/inkling2_graph.cpp:750-756](https://github.com/dartsoer-netizen/LuciRust/blob/332c8c276aacdb88dcdda3b8224295432946318c/server/src/inkling2/inkling2_graph.cpp#L750-L756), [inkling2/inkling2_2dsd_graph.cpp:952-958](https://github.com/dartsoer-netizen/LuciRust/blob/332c8c276aacdb88dcdda3b8224295432946318c/server/src/inkling2/inkling2_2dsd_graph.cpp#L952-L958) (2) | [qwen3/qwen3_backend.cpp:389-391](https://github.com/dartsoer-netizen/LuciRust/blob/332c8c276aacdb88dcdda3b8224295432946318c/server/src/qwen3/qwen3_backend.cpp#L389-L391), [laguna/laguna_backend.cpp:2708-2716](https://github.com/dartsoer-netizen/LuciRust/blob/332c8c276aacdb88dcdda3b8224295432946318c/server/src/laguna/laguna_backend.cpp#L2708-L2716), [qwen35moe/qwen35moe_backend.cpp:929-936](https://github.com/dartsoer-netizen/LuciRust/blob/332c8c276aacdb88dcdda3b8224295432946318c/server/src/qwen35moe/qwen35moe_backend.cpp#L929-L936), [qwen35/layer_split_forward.cpp:295-296](https://github.com/dartsoer-netizen/LuciRust/blob/332c8c276aacdb88dcdda3b8224295432946318c/server/src/qwen35/layer_split_forward.cpp#L295-L296) | Others loop inline with a cancel check. Inkling2 indexes chunks (`chunks[step - pass]`), so it needs a random-access plan. | None in `common/` | **common**: `ChunkPlan` |
| **Persistent device tensors**: a small context of N tensors plus one backend buffer that outlives graphs | Wavefront ring slot [inkling2/inkling2_graph.cpp:825-840](https://github.com/dartsoer-netizen/LuciRust/blob/332c8c276aacdb88dcdda3b8224295432946318c/server/src/inkling2/inkling2_graph.cpp#L825-L840), 2DSD ring slot [inkling2/inkling2_2dsd_graph.cpp:985-1005](https://github.com/dartsoer-netizen/LuciRust/blob/332c8c276aacdb88dcdda3b8224295432946318c/server/src/inkling2/inkling2_2dsd_graph.cpp#L985-L1005) (2), both freed by hand | [deepseek4/deepseek4_graph.cpp:9203-9222](https://github.com/dartsoer-netizen/LuciRust/blob/332c8c276aacdb88dcdda3b8224295432946318c/server/src/deepseek4/deepseek4_graph.cpp#L9203-L9222) (ping-pong state), [deepseek4/deepseek4_graph.cpp:10688-10698](https://github.com/dartsoer-netizen/LuciRust/blob/332c8c276aacdb88dcdda3b8224295432946318c/server/src/deepseek4/deepseek4_graph.cpp#L10688-L10698) (pipeline staging), [deepseek4/deepseek4_graph.cpp:12898-12906](https://github.com/dartsoer-netizen/LuciRust/blob/332c8c276aacdb88dcdda3b8224295432946318c/server/src/deepseek4/deepseek4_graph.cpp#L12898-L12906) (device residual) | Same pattern: context, tensors, `ggml_backend_alloc_ctx_tensors`, manual free. DeepSeek4 also creates events next to the buffer. | Caches (`kv/kv_cache.h`, `Inkling2Cache`) own their tensors at request level. No generic owner exists. | **common**: `DeviceTensors` |
| **Ring of per-chunk state**: 3 slots indexed `chunk % 3`, reallocated when `len` changes | [inkling2/inkling2_graph.cpp:758-773](https://github.com/dartsoer-netizen/LuciRust/blob/332c8c276aacdb88dcdda3b8224295432946318c/server/src/inkling2/inkling2_graph.cpp#L758-L773), [inkling2/inkling2_2dsd_graph.cpp:960-984](https://github.com/dartsoer-netizen/LuciRust/blob/332c8c276aacdb88dcdda3b8224295432946318c/server/src/inkling2/inkling2_2dsd_graph.cpp#L960-L984) (2, different layouts) | None; no other backend has a wavefront | n/a | n/a | **inkling2**: `Inkling2ChunkRing<State>` on top of `DeviceTensors` |
| **Graph lifecycle**: context, graph, gallocr or scheduler, compute, free | One-shot: [inkling2/inkling2_2dsd_graph.cpp:824-928](https://github.com/dartsoer-netizen/LuciRust/blob/332c8c276aacdb88dcdda3b8224295432946318c/server/src/inkling2/inkling2_2dsd_graph.cpp#L824-L928), [inkling2/inkling2_2dsd_graph.cpp:1016-1061](https://github.com/dartsoer-netizen/LuciRust/blob/332c8c276aacdb88dcdda3b8224295432946318c/server/src/inkling2/inkling2_2dsd_graph.cpp#L1016-L1061), [inkling2/inkling2_2dsd_graph.cpp:1081-1232](https://github.com/dartsoer-netizen/LuciRust/blob/332c8c276aacdb88dcdda3b8224295432946318c/server/src/inkling2/inkling2_2dsd_graph.cpp#L1081-L1232), [inkling2/inkling2_2dsd_graph.cpp:1246-1304](https://github.com/dartsoer-netizen/LuciRust/blob/332c8c276aacdb88dcdda3b8224295432946318c/server/src/inkling2/inkling2_2dsd_graph.cpp#L1246-L1304) (manual `ggml_free` / `ggml_gallocr_free` / retire); `std::optional<GraphArena>` one-shots at [inkling2/inkling2_graph.cpp:943](https://github.com/dartsoer-netizen/LuciRust/blob/332c8c276aacdb88dcdda3b8224295432946318c/server/src/inkling2/inkling2_graph.cpp#L943), [inkling2/inkling2_graph.cpp:1032](https://github.com/dartsoer-netizen/LuciRust/blob/332c8c276aacdb88dcdda3b8224295432946318c/server/src/inkling2/inkling2_graph.cpp#L1032), [inkling2/inkling2_graph.cpp:1368](https://github.com/dartsoer-netizen/LuciRust/blob/332c8c276aacdb88dcdda3b8224295432946318c/server/src/inkling2/inkling2_graph.cpp#L1368), [inkling2/inkling2_graph.cpp:1524](https://github.com/dartsoer-netizen/LuciRust/blob/332c8c276aacdb88dcdda3b8224295432946318c/server/src/inkling2/inkling2_graph.cpp#L1524); cached in 8 workspace structs ([inkling2/inkling2_cache.h:30-149](https://github.com/dartsoer-netizen/LuciRust/blob/332c8c276aacdb88dcdda3b8224295432946318c/server/src/inkling2/inkling2_cache.h#L30-L149)) | [qwen3/qwen3_backend.cpp:168-376](https://github.com/dartsoer-netizen/LuciRust/blob/332c8c276aacdb88dcdda3b8224295432946318c/server/src/qwen3/qwen3_backend.cpp#L168-L376) (and 6 more copies in that file), [gemma4/gemma4_graph.cpp:554-615](https://github.com/dartsoer-netizen/LuciRust/blob/332c8c276aacdb88dcdda3b8224295432946318c/server/src/gemma4/gemma4_graph.cpp#L554-L615), [laguna/laguna_target_graph.cpp:1074-1130](https://github.com/dartsoer-netizen/LuciRust/blob/332c8c276aacdb88dcdda3b8224295432946318c/server/src/laguna/laguna_target_graph.cpp#L1074-L1130), [common/moe_hybrid_ffn_eval.cpp:464-537](https://github.com/dartsoer-netizen/LuciRust/blob/332c8c276aacdb88dcdda3b8224295432946318c/server/src/common/moe_hybrid_ffn_eval.cpp#L464-L537) | Others never retire HIP graph captures. Each early return frees the context and allocator by hand. | `GraphArena` ([common/graph/graph_arena.h:25](https://github.com/dartsoer-netizen/LuciRust/blob/332c8c276aacdb88dcdda3b8224295432946318c/server/src/common/graph/graph_arena.h#L25)) owns context, allocator and scheduler, but not the graph, the allocation step or compute. `StepGraph` ([common/step_graph.h:39-141](https://github.com/dartsoer-netizen/LuciRust/blob/332c8c276aacdb88dcdda3b8224295432946318c/server/src/common/step_graph.h#L39-L141)) is a bag of ~50 named Qwen/DFlash tensors with free-function cleanup, and CLAUDE.md does not let this refactor change it. | **common**: `GraphDraft` + `GraphSession`, which **wrap** `GraphArena` |
| **Cached graph with a reuse key** | Forward workspace key fields [inkling2/inkling2_graph.cpp:603-620](https://github.com/dartsoer-netizen/LuciRust/blob/332c8c276aacdb88dcdda3b8224295432946318c/server/src/inkling2/inkling2_graph.cpp#L603-L620); phase map [inkling2/inkling2_2dsd_graph.cpp:761-769](https://github.com/dartsoer-netizen/LuciRust/blob/332c8c276aacdb88dcdda3b8224295432946318c/server/src/inkling2/inkling2_2dsd_graph.cpp#L761-L769); draft map [inkling2/inkling2_2dsd_draft.cpp:213-216](https://github.com/dartsoer-netizen/LuciRust/blob/332c8c276aacdb88dcdda3b8224295432946318c/server/src/inkling2/inkling2_2dsd_draft.cpp#L213-L216); DSpark draft slot [inkling2/inkling2_graph.cpp:1642-1646](https://github.com/dartsoer-netizen/LuciRust/blob/332c8c276aacdb88dcdda3b8224295432946318c/server/src/inkling2/inkling2_graph.cpp#L1642-L1646); store slot [inkling2/inkling2_graph.cpp:1520-1522](https://github.com/dartsoer-netizen/LuciRust/blob/332c8c276aacdb88dcdda3b8224295432946318c/server/src/inkling2/inkling2_graph.cpp#L1520-L1522); prefix-store array [inkling2/inkling2_2dsd_draft.cpp:118-121](https://github.com/dartsoer-netizen/LuciRust/blob/332c8c276aacdb88dcdda3b8224295432946318c/server/src/inkling2/inkling2_2dsd_draft.cpp#L118-L121); commit graph [inkling2/inkling2_2dsd_graph.cpp:1407-1432](https://github.com/dartsoer-netizen/LuciRust/blob/332c8c276aacdb88dcdda3b8224295432946318c/server/src/inkling2/inkling2_2dsd_graph.cpp#L1407-L1432); sampler [inkling2/inkling2_graph.cpp:669-686](https://github.com/dartsoer-netizen/LuciRust/blob/332c8c276aacdb88dcdda3b8224295432946318c/server/src/inkling2/inkling2_graph.cpp#L669-L686) (8) | `StepGraphCache` users [qwen35/batching/qwen35_batch_engine.h:416-417](https://github.com/dartsoer-netizen/LuciRust/blob/332c8c276aacdb88dcdda3b8224295432946318c/server/src/qwen35/batching/qwen35_batch_engine.h#L416-L417); DeepSeek4 slot table [deepseek4/deepseek4_graph.cpp:7914-7940](https://github.com/dartsoer-netizen/LuciRust/blob/332c8c276aacdb88dcdda3b8224295432946318c/server/src/deepseek4/deepseek4_graph.cpp#L7914-L7940) and layer-major cache [deepseek4/deepseek4_graph.cpp:9139-9180](https://github.com/dartsoer-netizen/LuciRust/blob/332c8c276aacdb88dcdda3b8224295432946318c/server/src/deepseek4/deepseek4_graph.cpp#L9139-L9180) | DeepSeek4 keeps its gallocr when a slot is rebuilt. `StepGraphCache` shares one gallocr across all entries and re-binds tensor addresses whenever the active entry changes ([common/step_graph.h:185-218](https://github.com/dartsoer-netizen/LuciRust/blob/332c8c276aacdb88dcdda3b8224295432946318c/server/src/common/step_graph.h#L185-L218)). | `StepGraphCache` ([common/step_graph.h:314-499](https://github.com/dartsoer-netizen/LuciRust/blob/332c8c276aacdb88dcdda3b8224295432946318c/server/src/common/step_graph.h#L314-L499)) | **inkling2**: a `std::map` / `std::array` of `std::unique_ptr<Entry>`. Rejected from `common/` (§2.9). |
| **Stage graph, cached or one-shot**: keep the graph when every stream is a full chunk, otherwise build, run once and drop | [inkling2/inkling2_graph.cpp:917-994](https://github.com/dartsoer-netizen/LuciRust/blob/332c8c276aacdb88dcdda3b8224295432946318c/server/src/inkling2/inkling2_graph.cpp#L917-L994), [inkling2/inkling2_graph.cpp:1009-1340](https://github.com/dartsoer-netizen/LuciRust/blob/332c8c276aacdb88dcdda3b8224295432946318c/server/src/inkling2/inkling2_graph.cpp#L1009-L1340), [inkling2/inkling2_graph.cpp:1343-1445](https://github.com/dartsoer-netizen/LuciRust/blob/332c8c276aacdb88dcdda3b8224295432946318c/server/src/inkling2/inkling2_graph.cpp#L1343-L1445) (3 stages) | None | n/a | n/a | **inkling2**: `Inkling2StageCache` |
| **Stream batch**: concatenate per-stream tensors along tokens, run a shared GEMM, slice back | [inkling2/inkling2_graph.cpp:998-1008](https://github.com/dartsoer-netizen/LuciRust/blob/332c8c276aacdb88dcdda3b8224295432946318c/server/src/inkling2/inkling2_graph.cpp#L998-L1008), [inkling2/inkling2_graph.cpp:1063-1071](https://github.com/dartsoer-netizen/LuciRust/blob/332c8c276aacdb88dcdda3b8224295432946318c/server/src/inkling2/inkling2_graph.cpp#L1063-L1071), [inkling2/inkling2_2dsd_graph.cpp:1066-1077](https://github.com/dartsoer-netizen/LuciRust/blob/332c8c276aacdb88dcdda3b8224295432946318c/server/src/inkling2/inkling2_2dsd_graph.cpp#L1066-L1077), [inkling2/inkling2_2dsd_graph.cpp:1114-1122](https://github.com/dartsoer-netizen/LuciRust/blob/332c8c276aacdb88dcdda3b8224295432946318c/server/src/inkling2/inkling2_2dsd_graph.cpp#L1114-L1122) (2) | Concatenation only: [qwen4exp/qwen4exp_graph.cpp:3754-3758](https://github.com/dartsoer-netizen/LuciRust/blob/332c8c276aacdb88dcdda3b8224295432946318c/server/src/qwen4exp/qwen4exp_graph.cpp#L3754-L3758), [qwen4exp/qwen4exp_graph.cpp:1695](https://github.com/dartsoer-netizen/LuciRust/blob/332c8c276aacdb88dcdda3b8224295432946318c/server/src/qwen4exp/qwen4exp_graph.cpp#L1695) | Qwen4Exp slices per slot through 3D head views, not token columns. Its prefill "streams" ([qwen4exp/qwen4exp_graph.cpp:1864-1879](https://github.com/dartsoer-netizen/LuciRust/blob/332c8c276aacdb88dcdda3b8224295432946318c/server/src/qwen4exp/qwen4exp_graph.cpp#L1864-L1879)) are interleaved sub-graphs, not concatenated. | `token_view` ([common/graph/tensor_views.h:20](https://github.com/dartsoer-netizen/LuciRust/blob/332c8c276aacdb88dcdda3b8224295432946318c/server/src/common/graph/tensor_views.h#L20)) | **common**: `concat_tokens` added next to `token_view`. **inkling2**: `Inkling2StreamBatch` (layout and the one-stream shortcut). |
| **Position upload**: `pos0 + i` into an I32 input | [inkling2/inkling2_graph.cpp:623-628](https://github.com/dartsoer-netizen/LuciRust/blob/332c8c276aacdb88dcdda3b8224295432946318c/server/src/inkling2/inkling2_graph.cpp#L623-L628), [inkling2/inkling2_graph.cpp:925-929](https://github.com/dartsoer-netizen/LuciRust/blob/332c8c276aacdb88dcdda3b8224295432946318c/server/src/inkling2/inkling2_graph.cpp#L925-L929), [inkling2/inkling2_graph.cpp:977-981](https://github.com/dartsoer-netizen/LuciRust/blob/332c8c276aacdb88dcdda3b8224295432946318c/server/src/inkling2/inkling2_graph.cpp#L977-L981), [inkling2/inkling2_graph.cpp:1015-1018](https://github.com/dartsoer-netizen/LuciRust/blob/332c8c276aacdb88dcdda3b8224295432946318c/server/src/inkling2/inkling2_graph.cpp#L1015-L1018), [inkling2/inkling2_graph.cpp:1275-1278](https://github.com/dartsoer-netizen/LuciRust/blob/332c8c276aacdb88dcdda3b8224295432946318c/server/src/inkling2/inkling2_graph.cpp#L1275-L1278), [inkling2/inkling2_graph.cpp:1346-1349](https://github.com/dartsoer-netizen/LuciRust/blob/332c8c276aacdb88dcdda3b8224295432946318c/server/src/inkling2/inkling2_graph.cpp#L1346-L1349), [inkling2/inkling2_graph.cpp:1417-1420](https://github.com/dartsoer-netizen/LuciRust/blob/332c8c276aacdb88dcdda3b8224295432946318c/server/src/inkling2/inkling2_graph.cpp#L1417-L1420), [inkling2/inkling2_graph.cpp:1587-1589](https://github.com/dartsoer-netizen/LuciRust/blob/332c8c276aacdb88dcdda3b8224295432946318c/server/src/inkling2/inkling2_graph.cpp#L1587-L1589), [inkling2/inkling2_graph.cpp:1779-1782](https://github.com/dartsoer-netizen/LuciRust/blob/332c8c276aacdb88dcdda3b8224295432946318c/server/src/inkling2/inkling2_graph.cpp#L1779-L1782), [inkling2/inkling2_2dsd_graph.cpp:254-260](https://github.com/dartsoer-netizen/LuciRust/blob/332c8c276aacdb88dcdda3b8224295432946318c/server/src/inkling2/inkling2_2dsd_graph.cpp#L254-L260) (10) | [qwen3/qwen3_backend.cpp:333-337](https://github.com/dartsoer-netizen/LuciRust/blob/332c8c276aacdb88dcdda3b8224295432946318c/server/src/qwen3/qwen3_backend.cpp#L333-L337), [gemma4/gemma4_graph.cpp:796-798](https://github.com/dartsoer-netizen/LuciRust/blob/332c8c276aacdb88dcdda3b8224295432946318c/server/src/gemma4/gemma4_graph.cpp#L796-L798), [gemma4/gemma4_graph.cpp:1029-1031](https://github.com/dartsoer-netizen/LuciRust/blob/332c8c276aacdb88dcdda3b8224295432946318c/server/src/gemma4/gemma4_graph.cpp#L1029-L1031), [laguna/laguna_target_graph.cpp:1596-1598](https://github.com/dartsoer-netizen/LuciRust/blob/332c8c276aacdb88dcdda3b8224295432946318c/server/src/laguna/laguna_target_graph.cpp#L1596-L1598), [laguna/laguna_target_graph.cpp:2223-2225](https://github.com/dartsoer-netizen/LuciRust/blob/332c8c276aacdb88dcdda3b8224295432946318c/server/src/laguna/laguna_target_graph.cpp#L2223-L2225) | DeepSeek4 ([deepseek4/deepseek4_graph.cpp:2539](https://github.com/dartsoer-netizen/LuciRust/blob/332c8c276aacdb88dcdda3b8224295432946318c/server/src/deepseek4/deepseek4_graph.cpp#L2539)) interns host values in a pool. Qwen35MoE ([qwen35moe/qwen35moe_backend.cpp:961-968](https://github.com/dartsoer-netizen/LuciRust/blob/332c8c276aacdb88dcdda3b8224295432946318c/server/src/qwen35moe/qwen35moe_backend.cpp#L961-L968)) writes 4-wide M-RoPE rows. | `ImmutableGraphInputPool` ([common/immutable_graph_input_pool.h:16](https://github.com/dartsoer-netizen/LuciRust/blob/332c8c276aacdb88dcdda3b8224295432946318c/server/src/common/immutable_graph_input_pool.h#L16)) interns host vectors and does no upload. | **common**: `upload_positions`. The Inkling2 `kv meta` `{pos0, kv_len, 0, kv_len}` stays **inkling2**. |
| **Persist list**: copy graph tensors into persistent tensors at the end of a stage | [inkling2/inkling2_graph.cpp:960-969](https://github.com/dartsoer-netizen/LuciRust/blob/332c8c276aacdb88dcdda3b8224295432946318c/server/src/inkling2/inkling2_graph.cpp#L960-L969), [inkling2/inkling2_graph.cpp:1247-1270](https://github.com/dartsoer-netizen/LuciRust/blob/332c8c276aacdb88dcdda3b8224295432946318c/server/src/inkling2/inkling2_graph.cpp#L1247-L1270), [inkling2/inkling2_2dsd_graph.cpp:1040-1047](https://github.com/dartsoer-netizen/LuciRust/blob/332c8c276aacdb88dcdda3b8224295432946318c/server/src/inkling2/inkling2_2dsd_graph.cpp#L1040-L1047), [inkling2/inkling2_2dsd_graph.cpp:1194-1216](https://github.com/dartsoer-netizen/LuciRust/blob/332c8c276aacdb88dcdda3b8224295432946318c/server/src/inkling2/inkling2_2dsd_graph.cpp#L1194-L1216); scatter variant `set_rows` [inkling2/inkling2_2dsd_graph.cpp:542-548](https://github.com/dartsoer-netizen/LuciRust/blob/332c8c276aacdb88dcdda3b8224295432946318c/server/src/inkling2/inkling2_2dsd_graph.cpp#L542-L548), [inkling2/inkling2_2dsd_graph.cpp:584-593](https://github.com/dartsoer-netizen/LuciRust/blob/332c8c276aacdb88dcdda3b8224295432946318c/server/src/inkling2/inkling2_2dsd_graph.cpp#L584-L593) | [gemma4/gemma4_graph.cpp:383](https://github.com/dartsoer-netizen/LuciRust/blob/332c8c276aacdb88dcdda3b8224295432946318c/server/src/gemma4/gemma4_graph.cpp#L383), [gemma4/gemma4_graph.cpp:395](https://github.com/dartsoer-netizen/LuciRust/blob/332c8c276aacdb88dcdda3b8224295432946318c/server/src/gemma4/gemma4_graph.cpp#L395); 19 sites in `qwen4exp_graph.cpp`, 16 in `deepseek4_graph.cpp` | Identical (`expand(cpy(src, dst))`). Which tensors are persisted is model-specific. | None | **common**: `GraphDraft::persist`. Choosing what to persist is **inkling2**. |
| **Compute on backend or scheduler** | [inkling2/inkling2_graph.cpp:641-656](https://github.com/dartsoer-netizen/LuciRust/blob/332c8c276aacdb88dcdda3b8224295432946318c/server/src/inkling2/inkling2_graph.cpp#L641-L656), [inkling2/inkling2_graph.cpp:1023-1026](https://github.com/dartsoer-netizen/LuciRust/blob/332c8c276aacdb88dcdda3b8224295432946318c/server/src/inkling2/inkling2_graph.cpp#L1023-L1026), [inkling2/inkling2_graph.cpp:1319-1332](https://github.com/dartsoer-netizen/LuciRust/blob/332c8c276aacdb88dcdda3b8224295432946318c/server/src/inkling2/inkling2_graph.cpp#L1319-L1332), [inkling2/inkling2_2dsd_graph.cpp:781-799](https://github.com/dartsoer-netizen/LuciRust/blob/332c8c276aacdb88dcdda3b8224295432946318c/server/src/inkling2/inkling2_2dsd_graph.cpp#L781-L799) (4) | [qwen4exp/qwen4exp_graph.cpp:3348](https://github.com/dartsoer-netizen/LuciRust/blob/332c8c276aacdb88dcdda3b8224295432946318c/server/src/qwen4exp/qwen4exp_graph.cpp#L3348), [deepseek4/deepseek4_fused_verify.inc:303-305](https://github.com/dartsoer-netizen/LuciRust/blob/332c8c276aacdb88dcdda3b8224295432946318c/server/src/deepseek4/deepseek4_fused_verify.inc#L303-L305) | Inkling2 also holds the expert GPU awake (`ggml_backend_cuda_hold`). That is a model policy and stays with the caller. | `GraphArena::sched()` exists; nothing computes. | **common**: `GraphSession::compute` / `compute_async`. The variant is fixed when the session is allocated. |
| **Expert-split scheduler and pinning**: scheduler over {target, expert, CPU}; graph inputs and non-view nodes pinned to target, listed nodes to the expert GPU | [inkling2/inkling2_graph.cpp:500-552](https://github.com/dartsoer-netizen/LuciRust/blob/332c8c276aacdb88dcdda3b8224295432946318c/server/src/inkling2/inkling2_graph.cpp#L500-L552), [inkling2/inkling2_graph.cpp:1293-1318](https://github.com/dartsoer-netizen/LuciRust/blob/332c8c276aacdb88dcdda3b8224295432946318c/server/src/inkling2/inkling2_graph.cpp#L1293-L1318), [inkling2/inkling2_2dsd_graph.cpp:456-485](https://github.com/dartsoer-netizen/LuciRust/blob/332c8c276aacdb88dcdda3b8224295432946318c/server/src/inkling2/inkling2_2dsd_graph.cpp#L456-L485) (3) | [qwen4exp/qwen4exp_graph.cpp:1818-1837](https://github.com/dartsoer-netizen/LuciRust/blob/332c8c276aacdb88dcdda3b8224295432946318c/server/src/qwen4exp/qwen4exp_graph.cpp#L1818-L1837) (`qwen4exp_pin_split`, the same loop), [qwen4exp/qwen4exp_graph.cpp:2684-2712](https://github.com/dartsoer-netizen/LuciRust/blob/332c8c276aacdb88dcdda3b8224295432946318c/server/src/qwen4exp/qwen4exp_graph.cpp#L2684-L2712) (`split_scheduler`, the same settings) | Qwen4Exp keeps the scheduler in its cache across graphs and sets `n_copies = 1` and anchored copies for prompts. DeepSeek4 ([deepseek4/deepseek4_fused_verify.inc:2105-2160](https://github.com/dartsoer-netizen/LuciRust/blob/332c8c276aacdb88dcdda3b8224295432946318c/server/src/deepseek4/deepseek4_fused_verify.inc#L2105-L2160)) pins explicit lists with other scheduler options and would not adopt this unchanged. | `moe_hybrid_*` runs hot and cold experts in **separate** graphs joined from the host. This is one scheduler graph, so the two stay separate. | **common**: `expert_split.h`, for a later Qwen4Exp adoption only (§6). Inkling2 keeps its scheduler and pinning code, moved verbatim with the code around it (§7, decision 1). |
| **HIP graph disable scope** | [inkling2/inkling2_graph.cpp:747](https://github.com/dartsoer-netizen/LuciRust/blob/332c8c276aacdb88dcdda3b8224295432946318c/server/src/inkling2/inkling2_graph.cpp#L747), [inkling2/inkling2_graph.cpp:644](https://github.com/dartsoer-netizen/LuciRust/blob/332c8c276aacdb88dcdda3b8224295432946318c/server/src/inkling2/inkling2_graph.cpp#L644), [inkling2/inkling2_graph.cpp:654](https://github.com/dartsoer-netizen/LuciRust/blob/332c8c276aacdb88dcdda3b8224295432946318c/server/src/inkling2/inkling2_graph.cpp#L654), [inkling2/inkling2_graph.cpp:1597](https://github.com/dartsoer-netizen/LuciRust/blob/332c8c276aacdb88dcdda3b8224295432946318c/server/src/inkling2/inkling2_graph.cpp#L1597) | 20 sites in other backends | n/a | `ScopedCudaGraphOverrides` ([common/cuda_graph_overrides.h:12](https://github.com/dartsoer-netizen/LuciRust/blob/332c8c276aacdb88dcdda3b8224295432946318c/server/src/common/cuda_graph_overrides.h#L12)) | **Reuse** as is |
| **Taps**: capture hidden states at listed layers and pack them | [inkling2/inkling2_graph.cpp:158-165](https://github.com/dartsoer-netizen/LuciRust/blob/332c8c276aacdb88dcdda3b8224295432946318c/server/src/inkling2/inkling2_graph.cpp#L158-L165), [inkling2/inkling2_graph.cpp:460-470](https://github.com/dartsoer-netizen/LuciRust/blob/332c8c276aacdb88dcdda3b8224295432946318c/server/src/inkling2/inkling2_graph.cpp#L460-L470), [inkling2/inkling2_graph.cpp:849-851](https://github.com/dartsoer-netizen/LuciRust/blob/332c8c276aacdb88dcdda3b8224295432946318c/server/src/inkling2/inkling2_graph.cpp#L849-L851), [inkling2/inkling2_graph.cpp:1094-1097](https://github.com/dartsoer-netizen/LuciRust/blob/332c8c276aacdb88dcdda3b8224295432946318c/server/src/inkling2/inkling2_graph.cpp#L1094-L1097), [inkling2/inkling2_graph.cpp:1390-1399](https://github.com/dartsoer-netizen/LuciRust/blob/332c8c276aacdb88dcdda3b8224295432946318c/server/src/inkling2/inkling2_graph.cpp#L1390-L1399), [inkling2/inkling2_2dsd_graph.cpp:536-547](https://github.com/dartsoer-netizen/LuciRust/blob/332c8c276aacdb88dcdda3b8224295432946318c/server/src/inkling2/inkling2_2dsd_graph.cpp#L536-L547), [inkling2/inkling2_2dsd_graph.cpp:575-593](https://github.com/dartsoer-netizen/LuciRust/blob/332c8c276aacdb88dcdda3b8224295432946318c/server/src/inkling2/inkling2_2dsd_graph.cpp#L575-L593), [inkling2/inkling2_2dsd_graph.cpp:609-624](https://github.com/dartsoer-netizen/LuciRust/blob/332c8c276aacdb88dcdda3b8224295432946318c/server/src/inkling2/inkling2_2dsd_graph.cpp#L609-L624), [inkling2/inkling2_2dsd_graph.cpp:853-866](https://github.com/dartsoer-netizen/LuciRust/blob/332c8c276aacdb88dcdda3b8224295432946318c/server/src/inkling2/inkling2_2dsd_graph.cpp#L853-L866), [inkling2/inkling2_2dsd_graph.cpp:1124-1138](https://github.com/dartsoer-netizen/LuciRust/blob/332c8c276aacdb88dcdda3b8224295432946318c/server/src/inkling2/inkling2_2dsd_graph.cpp#L1124-L1138) (10) | DFlash captures through `StepGraph::delta_captures` and `target_capture_index` ([common/dflash/dflash_capture.h:14](https://github.com/dartsoer-netizen/LuciRust/blob/332c8c276aacdb88dcdda3b8224295432946318c/server/src/common/dflash/dflash_capture.h#L14)) | Different layout ([n_embd, 4, T] vs a ring of rows) and different triggers (visit index vs physical layer) | `dflash_capture.*` is DFlash-specific | **inkling2**: `Inkling2TapCapture` |
| **Draft KV writer**: project context hidden to K/V, k-norm, NEOX RoPE, `set_rows` into the draft cache | [inkling2/inkling2_graph.cpp:1543-1559](https://github.com/dartsoer-netizen/LuciRust/blob/332c8c276aacdb88dcdda3b8224295432946318c/server/src/inkling2/inkling2_graph.cpp#L1543-L1559), [inkling2/inkling2_2dsd_draft.cpp:38-79](https://github.com/dartsoer-netizen/LuciRust/blob/332c8c276aacdb88dcdda3b8224295432946318c/server/src/inkling2/inkling2_2dsd_draft.cpp#L38-L79) (2) | DFlash draft concatenates context K/V each step ([draft/draft_graph.cpp:262-263](https://github.com/dartsoer-netizen/LuciRust/blob/332c8c276aacdb88dcdda3b8224295432946318c/server/src/draft/draft_graph.cpp#L262-L263)); no persistent writes | Different KV strategy | `dflash/dflash_draft_kv.*` | **inkling2**: `Inkling2DraftKvWriter`. The survey's Attention+KV row may share it later. |
| **Draft layer**: pre-norm attention over the draft KV with an on-device mask, then a SwiGLU FFN | [inkling2/inkling2_graph.cpp:1675-1708](https://github.com/dartsoer-netizen/LuciRust/blob/332c8c276aacdb88dcdda3b8224295432946318c/server/src/inkling2/inkling2_graph.cpp#L1675-L1708), [inkling2/inkling2_2dsd_draft.cpp:262-296](https://github.com/dartsoer-netizen/LuciRust/blob/332c8c276aacdb88dcdda3b8224295432946318c/server/src/inkling2/inkling2_2dsd_draft.cpp#L262-L296) (2) | [draft/draft_graph.cpp:164](https://github.com/dartsoer-netizen/LuciRust/blob/332c8c276aacdb88dcdda3b8224295432946318c/server/src/draft/draft_graph.cpp#L164) | Same as the row above | Survey rows "Dense FFN", "Attention + KV" | **inkling2**: `Inkling2DraftLayer`. Sharing the math belongs to the survey's track. |
| **RmsNorm** (block, survey §1): row-wise RMS with an optional gain | `rms_norm_w` ([inkling2/inkling2_graph_helpers.h:16-25](https://github.com/dartsoer-netizen/LuciRust/blob/332c8c276aacdb88dcdda3b8224295432946318c/server/src/inkling2/inkling2_graph_helpers.h#L16-L25), ~30 call sites), plus explicit `ggml_mul(ggml_rms_norm(...))` in the drafts ([inkling2/inkling2_graph.cpp:1550](https://github.com/dartsoer-netizen/LuciRust/blob/332c8c276aacdb88dcdda3b8224295432946318c/server/src/inkling2/inkling2_graph.cpp#L1550), [inkling2/inkling2_graph.cpp:1683-1684](https://github.com/dartsoer-netizen/LuciRust/blob/332c8c276aacdb88dcdda3b8224295432946318c/server/src/inkling2/inkling2_graph.cpp#L1683-L1684), [inkling2/inkling2_2dsd_draft.cpp:64](https://github.com/dartsoer-netizen/LuciRust/blob/332c8c276aacdb88dcdda3b8224295432946318c/server/src/inkling2/inkling2_2dsd_draft.cpp#L64), [inkling2/inkling2_2dsd_draft.cpp:270-271](https://github.com/dartsoer-netizen/LuciRust/blob/332c8c276aacdb88dcdda3b8224295432946318c/server/src/inkling2/inkling2_2dsd_draft.cpp#L270-L271)) | [gemma4/gemma4_graph.cpp:40-46](https://github.com/dartsoer-netizen/LuciRust/blob/332c8c276aacdb88dcdda3b8224295432946318c/server/src/gemma4/gemma4_graph.cpp#L40-L46), [laguna/laguna_target_graph.cpp:373-379](https://github.com/dartsoer-netizen/LuciRust/blob/332c8c276aacdb88dcdda3b8224295432946318c/server/src/laguna/laguna_target_graph.cpp#L373-L379), [qwen35/qwen35_ops.h:10-16](https://github.com/dartsoer-netizen/LuciRust/blob/332c8c276aacdb88dcdda3b8224295432946318c/server/src/qwen35/qwen35_ops.h#L10-L16) (13 call sites in Qwen35, Qwen35MoE, BailingMoE3) | The other three are the same function: promote to F32, then RMS, then mul. Inkling2 never promotes, and uses its batched custom op when shapes allow. | `ggml_graph_precision.h` ([common/ggml_graph_precision.h:7-16](https://github.com/dartsoer-netizen/LuciRust/blob/332c8c276aacdb88dcdda3b8224295432946318c/server/src/common/ggml_graph_precision.h#L7-L16)) has the promotion helpers | **common/blocks**: `RmsNorm` |
| **Linear** (block, survey §4): one projection group, packed or split | `Inkling2AttnProj` ([inkling2/inkling2_attn_proj.cpp:18-97](https://github.com/dartsoer-netizen/LuciRust/blob/332c8c276aacdb88dcdda3b8224295432946318c/server/src/inkling2/inkling2_attn_proj.cpp#L18-L97)): QGRS, QKVGRS and K/V+dyn packs built by the loader ([inkling2/inkling2_loader.cpp:700-722](https://github.com/dartsoer-netizen/LuciRust/blob/332c8c276aacdb88dcdda3b8224295432946318c/server/src/inkling2/inkling2_loader.cpp#L700-L722)) | Laguna QK alias ([laguna/laguna_target_graph.cpp:714-725](https://github.com/dartsoer-netizen/LuciRust/blob/332c8c276aacdb88dcdda3b8224295432946318c/server/src/laguna/laguna_target_graph.cpp#L714-L725) packed, [laguna/laguna_target_graph.cpp:739-747](https://github.com/dartsoer-netizen/LuciRust/blob/332c8c276aacdb88dcdda3b8224295432946318c/server/src/laguna/laguna_target_graph.cpp#L739-L747) split), shared gate/up ([laguna/laguna_target_graph.cpp:389-396](https://github.com/dartsoer-netizen/LuciRust/blob/332c8c276aacdb88dcdda3b8224295432946318c/server/src/laguna/laguna_target_graph.cpp#L389-L396)); loaders: [laguna/laguna_target_loader.cpp:440-475](https://github.com/dartsoer-netizen/LuciRust/blob/332c8c276aacdb88dcdda3b8224295432946318c/server/src/laguna/laguna_target_loader.cpp#L440-L475), [qwen35/gguf_target_loader.cpp:763-783](https://github.com/dartsoer-netizen/LuciRust/blob/332c8c276aacdb88dcdda3b8224295432946318c/server/src/qwen35/gguf_target_loader.cpp#L763-L783) | Laguna gates the packed product on T ≤ 8 (MMVQ bit-exactness) and adds `ggml_cont`. Inkling2 couples two packs (both global K/V pairs or neither). | `tensor_views.h` (row views); nothing decides packed vs split | **common/blocks**: `LinearWeights` + `Linear` |
| **Graph budget**: context bytes = `max_nodes · tensor_overhead + graph_overhead_custom + extra` | 15 sites | [gemma4/gemma4_graph.cpp:562-565](https://github.com/dartsoer-netizen/LuciRust/blob/332c8c276aacdb88dcdda3b8224295432946318c/server/src/gemma4/gemma4_graph.cpp#L562-L565) and most one-shots | Constants differ | `GraphArena` takes `ggml_init_params` | **common**: `GraphBudget`, part of `GraphDraft` |

## 2. Shared modules: header sketches

These sketches predate the rules in CLAUDE.md (Rules for the refactor) and §8. Where they differ, the rules and §8 win. PR B replaces §2.7–2.8 and §3.11–3.12.

The shared modules live in `common/graph/` (machinery, §2.1–2.6) and `common/blocks/` (layer math, §2.7–2.8), namespace `luce::common`. They take tensors and plain values, contain no model names, and each gets its own CPU unit test. None of them changes `StepGraph`, `StepGraphCache` or `kv/kv_cache.h`. They add to `GraphArena` and `tensor_views.h`, which this refactor created in PR #8.

Ownership notation used in every sketch: `// owns` marks a `std::unique_ptr` (ggml handles use the `ggml-cpp.h` aliases). `// borrows` marks a reference or raw pointer that the module does not free.

### 2.1 `graph_session.h`: `GraphBudget`, `GraphDraft`, `GraphSession`

The lifecycle is split into two types so that each object is complete when constructed. A draft can be built but not run. A session can be run but no longer built. Allocation can fail, so it is a factory that returns `nullptr`; there is no `init()`.

```cpp
// SPDX-License-Identifier: Apache-2.0
#pragma once
#include "common/graph/graph_arena.h"
#include "ggml.h"
#include "ggml-backend.h"
#include "ggml-cpp.h"
#include <functional>
#include <memory>
#include <vector>

namespace luce::common {

// Size of a graph's metadata context: max_nodes tensors and one custom graph
// of max_nodes nodes, plus extra bytes. This is the ggml_init_params every
// builder computes by hand today.
struct GraphBudget {
    size_t max_nodes   = 0;
    size_t extra_bytes = 0;
    ggml_init_params init_params() const;  // { max_nodes * tensor_overhead + graph_overhead_custom(max_nodes, false) + extra, nullptr, true }
};

// A graph under construction: a context and an empty graph. Nothing is
// allocated on a device yet.
class GraphDraft {
public:
    // Creates the context (through GraphArena) and ggml_new_graph_custom(ctx, max_nodes, false).
    // backend is where the graph will run and where captures keyed in the context
    // are retired; it must not be null (GGML_ASSERT). There is no way to build a
    // graph that skips capture retirement.
    GraphDraft(ggml_backend_t backend, const GraphBudget & budget);

    ggml_backend_t backend() const;

    ggml_context * ctx() const;
    ggml_cgraph *  gf() const;

    // New 1-D I32 tensor of n elements, marked as a graph input.
    ggml_tensor * input_i32(int64_t n);
    void expand(ggml_tensor * t);                        // ggml_build_forward_expand
    void output(ggml_tensor * t);                        // ggml_set_output + expand
    void persist(ggml_tensor * src, ggml_tensor * dst);  // expand(ggml_cpy(src, dst))

private:
    friend class GraphSession;
    ggml_backend_t              backend_;  // borrows: must outlive the draft and its session
    std::unique_ptr<GraphArena> arena_;    // owns: context, later the allocator or scheduler
    ggml_cgraph *               gf_;       // borrows: lives in arena_'s context
};

// An allocated graph, ready to run. The variant (gallocr on one backend, or a
// scheduler) is fixed by the factory that made it.
class GraphSession {
public:
    // gallocr on the draft backend's default buffer type. nullptr if allocation
    // fails; the draft is then destroyed, which retires its captures.
    static std::unique_ptr<GraphSession> allocate(std::unique_ptr<GraphDraft> draft);
    // Through sched, which the session then owns. pin runs after reset and
    // before ggml_backend_sched_alloc_graph. second_backend: as GraphArena::adopt_sched.
    static std::unique_ptr<GraphSession> allocate(std::unique_ptr<GraphDraft> draft, ggml_backend_sched_ptr sched,
                                                  ggml_backend_t second_backend,
                                                  const std::function<void(ggml_backend_sched_t, ggml_cgraph *)> & pin);

    ggml_status compute();        // synchronous: backend or scheduler
    ggml_status compute_async();  // returns after queueing
    void synchronize();           // no-op on the gallocr variant

    ggml_context *       ctx() const;    // to alias tensors into this graph's context
    ggml_cgraph *        gf() const;
    ggml_backend_sched_t sched() const;  // nullptr on the gallocr variant

private:
    explicit GraphSession(std::unique_ptr<GraphDraft> draft);
    std::unique_ptr<GraphDraft> draft_;  // owns: context, graph, allocator or scheduler (in its arena); computes on draft_->backend()
};

} // namespace luce::common
```

- Destruction order matches what `GraphArena` and the hand-written code do today: scheduler, allocator, retire captures, context.
- The compute backend is the retire backend, and it cannot be null. A null retire backend would silently skip capture retirement, the bug class fixed three times already. `GraphArena` itself still accepts null for its existing users; only `GraphDraft` refuses it.
- `std::function` is the only type erasure. It runs once per allocation, not per step.
- **Admission.** Second users: Gemma4 [gemma4/gemma4_graph.cpp:554-615](https://github.com/dartsoer-netizen/LuciRust/blob/332c8c276aacdb88dcdda3b8224295432946318c/server/src/gemma4/gemma4_graph.cpp#L554-L615), Laguna [laguna/laguna_target_graph.cpp:1074-1130](https://github.com/dartsoer-netizen/LuciRust/blob/332c8c276aacdb88dcdda3b8224295432946318c/server/src/laguna/laguna_target_graph.cpp#L1074-L1130) (the same function) and Qwen3 [qwen3/qwen3_backend.cpp:168-376](https://github.com/dartsoer-netizen/LuciRust/blob/332c8c276aacdb88dcdda3b8224295432946318c/server/src/qwen3/qwen3_backend.cpp#L168-L376). Gemma4 call site after adoption:

```cpp
bool compute_gemma4_split_projection(ggml_backend_t backend, const Gemma4Weights & w, ggml_tensor * act,
                                     int token_offset, int n_tokens,
                                     std::vector<int32_t> * out_argmax, std::vector<float> * out_logits) {
    auto draft = std::make_unique<GraphDraft>(backend, GraphBudget{ 64, 1 << 20 });
    ggml_tensor * logits = gemma4_softcap(draft->ctx(), w,
        ggml_mul_mat(draft->ctx(), w.output, gemma4_rms_norm_mul(draft->ctx(),
            token_view(draft->ctx(), act, token_offset, n_tokens), w.out_norm, w.norm_eps)));
    ggml_tensor * argmax = out_argmax ? ggml_argmax(draft->ctx(), logits) : nullptr;
    if (out_logits) draft->output(logits);
    if (argmax)     draft->output(argmax);
    auto s = GraphSession::allocate(std::move(draft));
    if (!s || s->compute() != GGML_STATUS_SUCCESS) return false;   // no manual frees
    read_rows(argmax, out_argmax, n_tokens);
    read_rows(logits, out_logits, (size_t) w.n_vocab * n_tokens);
    return true;
}
```

- **Gemma4 retires captures after adoption.** Today Gemma4 frees the context without retiring HIP graph captures keyed in it. After adoption the session retires them on `backend`, which is a behaviour change (a fix) and needs a GPU check with HIP graphs on.
- **Gemma4 caveat.** Gemma4 uses `ggml_new_graph` (default size); `GraphBudget` uses `ggml_new_graph_custom`. Gemma4 needs a budget variant with the default graph size, or its graph capacity changes. **Unclear** whether that is harmless. Gemma4 has no fingerprint test.
- `GraphSession` is the "GraphSession" the step plan names (step 8).

### 2.2 `device_tensors.h`: `DeviceTensors`

```cpp
// SPDX-License-Identifier: Apache-2.0
#pragma once
#include "ggml.h"
#include "ggml-backend.h"
#include "ggml-cpp.h"
#include <memory>
#include <vector>

namespace luce::common {

// Shape of one persistent 2-D tensor.
struct DeviceTensorSpec {
    ggml_type type;
    int64_t   ne0;
    int64_t   ne1;
};

// A fixed set of device tensors that outlive graphs: one metadata context and
// one backend buffer holding them all.
class DeviceTensors {
public:
    // Creates the tensors in spec order and allocates them on backend.
    // nullptr if the context or the buffer cannot be created.
    static std::unique_ptr<DeviceTensors> create(ggml_backend_t backend, const std::vector<DeviceTensorSpec> & specs);

    ggml_tensor * at(size_t i) const;  // borrows: lives in ctx_
    size_t        size() const;

private:
    DeviceTensors(ggml_context_ptr ctx, std::vector<ggml_tensor *> tensors, ggml_backend_buffer_ptr buf);
    ggml_context_ptr           ctx_;      // owns: tensor metadata
    std::vector<ggml_tensor *> tensors_;  // borrows: in ctx_
    ggml_backend_buffer_ptr    buf_;      // owns: device memory; declared last, so it is freed before ctx_, as today
};

} // namespace luce::common
```

**Admission.** Second user: DeepSeek4, three copies ([deepseek4/deepseek4_graph.cpp:9203-9222](https://github.com/dartsoer-netizen/LuciRust/blob/332c8c276aacdb88dcdda3b8224295432946318c/server/src/deepseek4/deepseek4_graph.cpp#L9203-L9222), [deepseek4/deepseek4_graph.cpp:10688-10698](https://github.com/dartsoer-netizen/LuciRust/blob/332c8c276aacdb88dcdda3b8224295432946318c/server/src/deepseek4/deepseek4_graph.cpp#L10688-L10698), [deepseek4/deepseek4_graph.cpp:12898-12906](https://github.com/dartsoer-netizen/LuciRust/blob/332c8c276aacdb88dcdda3b8224295432946318c/server/src/deepseek4/deepseek4_graph.cpp#L12898-L12906)). Ping-pong state call site:

```cpp
// was: state_ctx / state_buf / state_a / state_b with manual frees on every failure path
std::unique_ptr<DeviceTensors> state = cache_hit
    ? std::move(graph_cache->state)
    : DeviceTensors::create(backend, { { GGML_TYPE_F32, hc_dim, n_tokens },
                                       { GGML_TYPE_F32, hc_dim, n_tokens } });
if (!state) {
    if (cache_build) graph_cache->destroy();
    return -1;
}
ggml_tensor * state_a = state->at(0);
ggml_tensor * state_b = state->at(1);
// ... graph uses state_a / state_b ...
if (cache_build) graph_cache->state = std::move(state);
```

### 2.3 `chunk_plan.h`: `TokenChunk`, `ChunkPlan`

```cpp
// SPDX-License-Identifier: Apache-2.0
#pragma once
#include <vector>

namespace luce::common {

struct TokenChunk {
    int off;  // first token, relative to the request's tokens
    int len;  // tokens in the chunk (only the last chunk can be shorter than chunk_size)
    int pos;  // position of the first token (pos0 + off)
};

// [pos0, pos0 + n_tokens) cut into chunks of chunk_size tokens, in order.
class ChunkPlan {
public:
    ChunkPlan(int n_tokens, int chunk_size, int pos0);  // chunk_size > 0; n_tokens >= 0

    int                size() const;
    const TokenChunk & operator[](int i) const;
    bool               is_full(int i) const;  // len == chunk_size
    std::vector<TokenChunk>::const_iterator begin() const;
    std::vector<TokenChunk>::const_iterator end() const;

private:
    int                     chunk_size_;
    std::vector<TokenChunk> chunks_;  // owns (by value)
};

} // namespace luce::common
```

**Admission.** Second users: Qwen3 [qwen3/qwen3_backend.cpp:389-391](https://github.com/dartsoer-netizen/LuciRust/blob/332c8c276aacdb88dcdda3b8224295432946318c/server/src/qwen3/qwen3_backend.cpp#L389-L391), Laguna [laguna/laguna_backend.cpp:2708-2716](https://github.com/dartsoer-netizen/LuciRust/blob/332c8c276aacdb88dcdda3b8224295432946318c/server/src/laguna/laguna_backend.cpp#L2708-L2716) and Qwen35MoE [qwen35moe/qwen35moe_backend.cpp:929-936](https://github.com/dartsoer-netizen/LuciRust/blob/332c8c276aacdb88dcdda3b8224295432946318c/server/src/qwen35moe/qwen35moe_backend.cpp#L929-L936). Laguna call site:

```cpp
for (const TokenChunk & ch : ChunkPlan(N, prefill_chunk, /*pos0=*/0)) {
    if (out_io.is_cancelled()) {
        step_graph_destroy(prefill_sg);
        // ... unchanged cleanup ...
        result.succeed();
        return result;
    }
    step_graph_free(prefill_sg);
    // ... was chunk_start / chunk_len: now ch.off / ch.len ...
}
```

### 2.4 `graph_inputs.h`: `upload_positions`

```cpp
// SPDX-License-Identifier: Apache-2.0
#pragma once
#include "ggml.h"
#include <cstdint>

namespace luce::common {

// Writes pos0, pos0 + 1, ..., pos0 + n - 1 into the first n elements of the
// I32 tensor t (synchronous ggml_backend_tensor_set, as every caller does today).
void upload_positions(ggml_tensor * t, int32_t pos0, int n);

} // namespace luce::common
```

**Admission.** Second users: Qwen3 [qwen3/qwen3_backend.cpp:333-337](https://github.com/dartsoer-netizen/LuciRust/blob/332c8c276aacdb88dcdda3b8224295432946318c/server/src/qwen3/qwen3_backend.cpp#L333-L337), Gemma4 [gemma4/gemma4_graph.cpp:796-798](https://github.com/dartsoer-netizen/LuciRust/blob/332c8c276aacdb88dcdda3b8224295432946318c/server/src/gemma4/gemma4_graph.cpp#L796-L798) and [gemma4/gemma4_graph.cpp:1029-1031](https://github.com/dartsoer-netizen/LuciRust/blob/332c8c276aacdb88dcdda3b8224295432946318c/server/src/gemma4/gemma4_graph.cpp#L1029-L1031), Laguna [laguna/laguna_target_graph.cpp:1596-1598](https://github.com/dartsoer-netizen/LuciRust/blob/332c8c276aacdb88dcdda3b8224295432946318c/server/src/laguna/laguna_target_graph.cpp#L1596-L1598) and [laguna/laguna_target_graph.cpp:2223-2225](https://github.com/dartsoer-netizen/LuciRust/blob/332c8c276aacdb88dcdda3b8224295432946318c/server/src/laguna/laguna_target_graph.cpp#L2223-L2225). Gemma4 call site:

```cpp
ggml_backend_tensor_set(ie, embed, 0, ggml_nbytes(ie));
upload_positions(pp, kv_start, n_tokens);   // was: vector, loop, tensor_set
if (!kvi_full && kvflash) {
    // ... unchanged ...
}
```

Gemma4 sizes its upload with `ggml_nbytes(pp)` and the helper uses `n`; for the I32 `[n_tokens]` input they are equal.

### 2.5 `tensor_views.h` (existing): add `concat_tokens`

```cpp
// parts[0] when n == 1; otherwise ggml_concat(c, ..., parts[i], 1) folded left
// in order, which is exactly the node sequence the inline loops build today.
ggml_tensor * concat_tokens(ggml_context * c, ggml_tensor * const * parts, int n);
```

**Admission.** Second user: Qwen4Exp [qwen4exp/qwen4exp_graph.cpp:3754-3758](https://github.com/dartsoer-netizen/LuciRust/blob/332c8c276aacdb88dcdda3b8224295432946318c/server/src/qwen4exp/qwen4exp_graph.cpp#L3754-L3758):

```cpp
std::vector<ggml_tensor *> embs(n), hids(n);
for (int s = 0; s < n; ++s) {
    embs[s] = ggml_get_rows(ctx, w.mtp_embd,
        ggml_view_1d(ctx, caches[s]->mtp_chain_ids, 1, (rank - 1) * sizeof(int32_t)));
    hids[s] = caches[s]->mtp_chain_hidden;
}
ggml_tensor * res = mtp_input(ctx, w, concat_tokens(ctx, embs.data(), n), concat_tokens(ctx, hids.data(), n));
```

This changes when the `get_rows` nodes are created relative to the concats (all rows first, then the concats). The Qwen4Exp graph would then have a different node order. Any adoption needs a Qwen4Exp fingerprint first (§6).

### 2.6 `expert_split.h`: scheduler and pinning for a single graph split over two GPUs

```cpp
// SPDX-License-Identifier: Apache-2.0
#pragma once
#include "ggml.h"
#include "ggml-backend.h"
#include "ggml-cpp.h"
#include <vector>

namespace luce::common {

struct ExpertSplitBackends {
    ggml_backend_t target;  // borrows: the main GPU
    ggml_backend_t expert;  // borrows: the GPU that runs the listed nodes
    ggml_backend_t host;    // borrows: the CPU backend the scheduler needs last
};

struct ExpertSplitOptions {
    size_t max_nodes = 0;
    bool   copy_tail = true;  // ggml_backend_cuda_set_copy_tail on both GPUs (a per-backend setting, not per scheduler)
};

// Parallel scheduler over {target, expert, host}, op offload off, with a late
// cross-input split. nullptr if ggml_backend_sched_new fails.
ggml_backend_sched_ptr make_expert_split_sched(const ExpertSplitBackends & b, const ExpertSplitOptions & opt);

// Pins every unallocated graph input (through views) and every non-view node
// the target supports to target, and expert_nodes to expert. sched must be reset.
void pin_expert_split(ggml_backend_sched_t sched, ggml_cgraph * gf, const ExpertSplitBackends & b,
                      const std::vector<ggml_tensor *> & expert_nodes);

} // namespace luce::common
```

- **Admission.** Second user: Qwen4Exp. `qwen4exp_pin_split` ([qwen4exp/qwen4exp_graph.cpp:1818-1837](https://github.com/dartsoer-netizen/LuciRust/blob/332c8c276aacdb88dcdda3b8224295432946318c/server/src/qwen4exp/qwen4exp_graph.cpp#L1818-L1837)) is the same loop, and `split_scheduler` ([qwen4exp/qwen4exp_graph.cpp:2684-2712](https://github.com/dartsoer-netizen/LuciRust/blob/332c8c276aacdb88dcdda3b8224295432946318c/server/src/qwen4exp/qwen4exp_graph.cpp#L2684-L2712)) uses the same settings.
- **Not used by Inkling2 in steps 6–9** (§7, decision 1). It is implemented with the Qwen4Exp adoption (§6). `copy_tail` stays an option because the Inkling2 target wavefront leaves it off ([inkling2/inkling2_graph.cpp:1293-1299](https://github.com/dartsoer-netizen/LuciRust/blob/332c8c276aacdb88dcdda3b8224295432946318c/server/src/inkling2/inkling2_graph.cpp#L1293-L1299)), in case Inkling2 adopts later.

```cpp
static ggml_backend_sched_t split_scheduler(ggml_backend_t backend, const Qwen4ExpWeights & w, Qwen4ExpCache & cache,
                                            Qwen4ExpDecodeWorkspace * pool, bool verify, bool short_batch) {
    Qwen4ExpCache & owner = split_owner(cache);
    ggml_backend_sched_ptr & sched = verify && pool ? pool->sched
                                   : short_batch ? owner.split_sched_short : owner.split_sched;
    if (!sched) {
        if (!owner.split_cpu) owner.split_cpu = ggml_backend_cpu_init();
        sched = make_expert_split_sched({ backend, w.expert_backend, owner.split_cpu },
                                        { kQwen4ExpGraphNodes, /*copy_tail=*/true });
        if (sched && !short_batch) {
            ggml_backend_sched_set_n_copies(sched.get(), 1);
            ggml_backend_sched_set_anchored_copies(sched.get(), true);
        }
    }
    return sched.get();
}
// qwen4exp_pin_split(sched, gf, target, expert, nodes) -> pin_expert_split(sched, gf, { target, expert, nullptr }, nodes)
```

This assumes the Qwen4Exp scheduler fields become `ggml_backend_sched_ptr`. **Unclear** whether the host backend may be null when only pinning; the sketch never reads `host` in `pin_expert_split`.

### 2.7 `common/blocks/rms_norm.h`: `RmsNorm` (step 6d, survey §1)

```cpp
#pragma once
#include "ggml.h"

namespace luce::common {

// A fused weighted-RMS kernel that a model supplies (Inkling2's batched op).
// accepts() guards type, shape and stride, so it runs on every call: shapes
// differ between calls. Which kernel is used is fixed at construction.
class RmsNormKernel {
public:
    virtual ~RmsNormKernel() = default;
    virtual bool          accepts(const ggml_tensor * x, const ggml_tensor * gain) const = 0;
    virtual ggml_tensor * build(ggml_context * c, ggml_tensor * x, ggml_tensor * gain, float eps) const = 0;
};

// Plain parameter bundle.
struct RmsNormSpec {
    float eps;
    bool  promote_f32;   // cast input, then gain, to F32 first (graph_tensor_f32), as Qwen35 / Gemma4 / Laguna do
};

// RMS over ne[0] of x, then times gain if there is one.
// Nodes: [cast x] [cast gain] rms_norm [mul], or the fused kernel's nodes.
class RmsNorm {
public:
    // gain: null for plain RMS. fused: null, or a kernel that outlives this object.
    RmsNorm(ggml_tensor * gain, RmsNormSpec spec, const RmsNormKernel * fused = nullptr);
    ggml_tensor * operator()(ggml_context * c, ggml_tensor * x) const;
private:
    ggml_tensor *         gain_;   // borrows: a model weight
    RmsNormSpec           spec_;
    const RmsNormKernel * fused_;  // borrows, may be null
};

} // namespace luce::common
```

- `RmsNorm` is a value: no resources, cheap to build per call site.
- The fused-kernel hook is an interface because it is a real substitution: two kernels for the same math. In Rust it is a trait object. Inkling2's implementation (§3.12) stays in `inkling2/`, because the op is Inkling2's own (`GGML_INKLING2_RMS_NORM_BATCHED`) and shared modules may not name a model.
- Inkling2 never promotes. Its fallback is `ggml_mul(ggml_rms_norm(x), w)` with no casts ([inkling2/inkling2_graph_helpers.h:16-25](https://github.com/dartsoer-netizen/LuciRust/blob/332c8c276aacdb88dcdda3b8224295432946318c/server/src/inkling2/inkling2_graph_helpers.h#L16-L25)), so it uses `promote_f32 = false`.
- RoPE, L2 norm, group norm, HC reductions and the loop/conv fusions with extra outputs are outside this block (survey §1, "Outside the core").

**Second users.** Three backends carry the same four-line function. Its nodes are casts (only for non-F32 tensors), `rms_norm` and `mul`, which match `RmsNorm` with `promote_f32 = true`:

| Backend | Code it replaces |
|---|---|
| Gemma4 | `gemma4_rms_norm_mul` [gemma4/gemma4_graph.cpp:40-46](https://github.com/dartsoer-netizen/LuciRust/blob/332c8c276aacdb88dcdda3b8224295432946318c/server/src/gemma4/gemma4_graph.cpp#L40-L46) |
| Laguna | `laguna_rms_norm_mul` [laguna/laguna_target_graph.cpp:373-379](https://github.com/dartsoer-netizen/LuciRust/blob/332c8c276aacdb88dcdda3b8224295432946318c/server/src/laguna/laguna_target_graph.cpp#L373-L379) |
| Qwen35, Qwen35MoE, BailingMoE3 | `rms_norm_mul` [qwen35/qwen35_ops.h:10-16](https://github.com/dartsoer-netizen/LuciRust/blob/332c8c276aacdb88dcdda3b8224295432946318c/server/src/qwen35/qwen35_ops.h#L10-L16), 13 call sites, for example [qwen35/qwen35_target_graph.cpp:1218](https://github.com/dartsoer-netizen/LuciRust/blob/332c8c276aacdb88dcdda3b8224295432946318c/server/src/qwen35/qwen35_target_graph.cpp#L1218), [bailingmoe3/bailingmoe3_graph.cpp:80](https://github.com/dartsoer-netizen/LuciRust/blob/332c8c276aacdb88dcdda3b8224295432946318c/server/src/bailingmoe3/bailingmoe3_graph.cpp#L80) |

```cpp
// gemma4_graph.cpp:40-46, after
static ggml_tensor * gemma4_rms_norm_mul(ggml_context * ctx, ggml_tensor * x,
                                         ggml_tensor * weight, float eps = GEMMA4_EPS) {
    return RmsNorm(weight, { eps, /*promote_f32=*/true })(ctx, x);
}
// Laguna is the same with LAGUNA_EPS. qwen35_ops.h's rms_norm_mul becomes the same body,
// so its 13 call sites do not change.
```

Gemma4's plain norms (no gain) might also fit `RmsNorm(nullptr, …)`. **Unclear**: I did not check whether they promote.

### 2.8 `common/blocks/linear.h`: `LinearWeights`, `LinearPlan`, `LinearOutputs` (step 6d, survey §4)

The survey asks to keep two questions apart. *Packing* (load time) is how a group of logical outputs is stored. The *product decision* (graph time) is whether one build uses one product over a pack or separate products. Today Inkling2 decides both in `Inkling2AttnProj` and the loader, and Laguna and Qwen35 decide both in their own code.

```cpp
#pragma once
#include "ggml.h"
#include <cstdint>
#include <vector>

namespace luce::common {

// ---- Packing: how a packed matrix was made. It says what the loader checked,
// never how the graph uses the pack.
enum class PackSource {
    File,     // packed in the GGUF; no split parts exist
    Alias,    // zero-copy view over adjacent, equal-type part rows (Laguna, Qwen35)
    Copy,     // new tensor holding the equal-type part bytes back to back (Inkling2 target)
    Convert,  // new tensor; parts converted to one type and written at row offsets (Inkling2 drafts)
};

// Plain result bundle. reason is a static string, null when ok.
struct PackCheck { bool ok; const char * reason; };

// Load side: may these parts be packed this way? Copy and Alias need one type and one
// input width; Alias also needs adjacent rows and no padding; Convert needs one input
// width and destination rows that fit. Never says yes to reinterpreting mixed-type bytes (#1114).
PackCheck check_pack(const std::vector<const ggml_tensor *> & parts, PackSource source);

// ---- Layout of one projection site. Plain bundles.
struct LinearPart {
    ggml_tensor * w;      // its own matrix; null if the part is absent here (e.g. dyn taps on SWA layers)
    int           input;  // input slot it reads
};
struct LinearPack {
    ggml_tensor *    w;       // null when the loader did not build it
    std::vector<int> parts;   // in row order
    PackSource       source;
};
// Packs that are used all or none, and the order of the separate products when none is.
struct LinearGroup {
    std::vector<LinearPack> packs;
    std::vector<int>        split_order;
};

// Alternatives are tried in order. A non-last alternative is taken only if every pack
// in it can be used. In the last one each group packs or splits on its own.
class LinearWeights {
public:
    // Checks each present pack against its parts: same ne[0], rows add up, and for Copy
    // the same type. GGML_ASSERT on failure: a pack that does not match its parts is a loader bug.
    LinearWeights(std::vector<LinearPart> parts, std::vector<std::vector<LinearGroup>> alternatives);
    int                                           n_parts() const;
    const LinearPart &                            part(int i) const;
    const std::vector<std::vector<LinearGroup>> & alternatives() const;
private:
    std::vector<LinearPart>               parts_;         // borrows each w: model weight buffers own them
    std::vector<std::vector<LinearGroup>> alternatives_;  // borrows each pack w
};

// ---- Product decision for one build. Plain bundle.
struct LinearRequest {
    std::vector<ggml_tensor *> inputs;  // one per slot; borrowed graph tensors
    bool same_input;    // the caller states that every slot carries one input, so a pack may
                        // span slots. Stated, not derived from pointers (see below).
    bool allow_packed;  // the caller's policy: Laguna T <= 8, Qwen35 row-stack exactness, Inkling2 always true
};

// Pure: no context, so a CPU test checks every choice without building a graph.
class LinearPlan {
public:
    struct Product {                 // one ggml_mul_mat
        ggml_tensor *    w;          // borrows
        int              input;
        std::vector<int> parts;      // one part for a separate product, the pack's parts for a packed one
        bool             packed;
    };
    LinearPlan(const LinearWeights & w, const LinearRequest & r);
    const std::vector<Product> & products() const;
private:
    std::vector<Product> products_;
};

// Builds the products in plan order. Each packed product is followed by its row views
// (row_view_2d), part by part, which is the order Inkling2AttnProj uses today.
class LinearOutputs {
public:
    LinearOutputs(ggml_context * c, const LinearPlan & plan, const LinearRequest & r);
    ggml_tensor * part(int i) const;     // null if the part has no matrix in this layout
    ggml_tensor * packed(int i) const;   // the product of the i-th product if it is packed, else null
private:
    std::vector<ggml_tensor *> parts_;   // borrows: graph tensors in c
    std::vector<ggml_tensor *> packed_;  // borrows: graph tensors in c
};

} // namespace luce::common
```

Ownership: nothing in `linear.h` owns. Weights live in the model's buffers, graph tensors in the caller's context. All three classes are values.

- **The product decision has no model policy in it.** `allow_packed` carries the model's reason. Laguna: decode widths only, because MMQ changes the partial-sum order ([laguna/laguna_target_graph.cpp:706-710](https://github.com/dartsoer-netizen/LuciRust/blob/332c8c276aacdb88dcdda3b8224295432946318c/server/src/laguna/laguna_target_graph.cpp#L706-L710)). Qwen35: the backend vouches for row-stack exactness ([qwen35/qwen35_target_graph.cpp:1102-1112](https://github.com/dartsoer-netizen/LuciRust/blob/332c8c276aacdb88dcdda3b8224295432946318c/server/src/qwen35/qwen35_target_graph.cpp#L1102-L1112)).
- **Input identity is stated, not derived.** Inkling2 passes `same_qkv` explicitly, and the wavefront passes `false` ([inkling2/inkling2_graph.cpp:1135](https://github.com/dartsoer-netizen/LuciRust/blob/332c8c276aacdb88dcdda3b8224295432946318c/server/src/inkling2/inkling2_graph.cpp#L1135)). **Unclear** whether its three inputs can be one pointer when there is a single stream on an SWA layer without the loop. If they can, a pointer test would pick the six-part product where today's code splits, so the design keeps the caller's flag.
- **Packed products stay visible.** Laguna mode 3 and the shared gate/up use the packed product directly (reshape and norm, or `ggml_swiglu`) and never read the views. Views nobody reads are not in the graph, because `ggml_build_forward_expand` only walks ancestors.
- `check_pack` has no user in steps 6–9, because the loaders are out of scope. It is in the sketch so that the #1114 rule has one home. It is implemented when the first loader adopts it (§6).
- MoE stacks (expert axis), latent projections with a norm in between (DeepSeek4, BailingMoE3), and Gemma4's missing V are outside this block (survey §4, "Outside the core").

**Second user: Laguna.** Its fused QK site ([laguna/laguna_target_graph.cpp:714-747](https://github.com/dartsoer-netizen/LuciRust/blob/332c8c276aacdb88dcdda3b8224295432946318c/server/src/laguna/laguna_target_graph.cpp#L714-L747)) chooses between the alias `wqk` and separate `wq` / `wk`, and its shared gate/up ([laguna/laguna_target_graph.cpp:385-396](https://github.com/dartsoer-netizen/LuciRust/blob/332c8c276aacdb88dcdda3b8224295432946318c/server/src/laguna/laguna_target_graph.cpp#L385-L396)) between `shexp_gu` and separate gate and up. The alias is built at [laguna/laguna_target_loader.cpp:440-475](https://github.com/dartsoer-netizen/LuciRust/blob/332c8c276aacdb88dcdda3b8224295432946318c/server/src/laguna/laguna_target_loader.cpp#L440-L475).

```cpp
// laguna_target_graph.cpp:714-747, after (the env-selected modes 1-3 stay Laguna's)
const LinearWeights qk({ { L.wq, 0 }, { L.wk, 0 } },
                       { { LinearGroup{ { { L.wqk, { 0, 1 }, PackSource::Alias } }, { 0, 1 } } } });
const LinearRequest req{ { cur }, /*same_input=*/true, /*allow_packed=*/L.qk_norm_f && qk_layer_on };
const LinearOutputs p(ctx, LinearPlan(qk, req), req);
if (ggml_tensor * qkmm = p.packed(0)) {
    qk_fused = mode_specific_qk(ctx, qkmm, L);           // today's modes 1, 2, 3
} else {
    Qcur = laguna_rms_norm_mul(ctx, ggml_reshape_3d(ctx, p.part(0), head_dim, n_head, n_tokens), L.q_norm);
    Kcur = laguna_rms_norm_mul(ctx, ggml_reshape_3d(ctx, p.part(1), head_dim, n_head_kv, n_tokens), L.k_norm);
}
```

**Third user: Qwen35.** The gate/up alias stack ([qwen35/gguf_target_loader.cpp:763-783](https://github.com/dartsoer-netizen/LuciRust/blob/332c8c276aacdb88dcdda3b8224295432946318c/server/src/qwen35/gguf_target_loader.cpp#L763-L783), used at [qwen35/qwen35_target_graph.cpp:1114-1129](https://github.com/dartsoer-netizen/LuciRust/blob/332c8c276aacdb88dcdda3b8224295432946318c/server/src/qwen35/qwen35_target_graph.cpp#L1114-L1129)) has the same shape, with `allow_packed = glue_gate_up_stack(L, backend, n_tokens)`. Its views use `ggml_view_2d` with `nb[1]` and an element-size offset. **Unclear** whether these are byte-identical to `row_view_2d`'s views; a Qwen35 fingerprint decides.

### 2.9 Rejected from `common/`

| Candidate | Why it stays out of `common/` |
|---|---|
| Keyed graph cache `GraphCache<Key, Entry>` | Inkling2 needs no eviction, so a `std::map<Key, std::unique_ptr<Entry>>` is the standard library and a wrapper adds nothing. Eviction exists in `StepGraphCache`, but that cache shares one gallocr and re-binds addresses on each switch. Inkling2 keeps one allocation per entry so each cached graph keeps its addresses and replays its capture. Re-binding on every switch between verify widths 2..8 and phase buckets would change that. The cost is **unclear** (not measured), and `StepGraph` may not be changed. The DeepSeek4 slot table ([deepseek4/deepseek4_graph.cpp:7914-7940](https://github.com/dartsoer-netizen/LuciRust/blob/332c8c276aacdb88dcdda3b8224295432946318c/server/src/deepseek4/deepseek4_graph.cpp#L7914-L7940)) has eviction and retains the gallocr per slot: a third policy. No shared module covers all three without flags, so this is rejected. |
| Ring of per-chunk state | Only the wavefront uses it, and its two layouts are model-specific. The generic half is `DeviceTensors`. |
| Wavefront schedule and stage cache | No other backend has a wavefront. The Qwen4Exp pipelined streams ([qwen4exp/qwen4exp_graph.cpp:2097-2111](https://github.com/dartsoer-netizen/LuciRust/blob/332c8c276aacdb88dcdda3b8224295432946318c/server/src/qwen4exp/qwen4exp_graph.cpp#L2097-L2111)) interleave layers of separate streams instead of batching passes. |
| Stream layout and slice (`Inkling2StreamBatch`) | Qwen4Exp slices per-slot 3D head views, not token columns. Only the concatenation is shared (§2.5). |
| `kv meta` upload `{pos0, kv_len, 0, kv_len}` | An input format of the Inkling2 attention ops |
| Tap capture, draft KV writer, draft layer | Model-specific layouts. The draft math is a candidate for the survey's block track, not for machinery. |
| Sched-or-backend compute as a free function | Covered by `GraphSession::compute` |

## 3. Inkling2-specific modules: header sketches

These sketches predate the rules in CLAUDE.md (Rules for the refactor) and §8. Where they differ, the rules and §8 win. PR B replaces §2.7–2.8 and §3.11–3.12.

Everything here is in `server/src/inkling2/`, namespace `luce::common`, and builds on `Inkling2StepCtx`. Weights and caches are borrowed (`const Inkling2Weights &`, `Inkling2Cache &`). Graph tensors are borrowed raw pointers that live in a `GraphDraft`'s context. Variants are chosen in constructors from the step mode and the weight types, so no `build()` branches on them per call.

### 3.1 `inkling2_layer_inputs.h`: attention-residual state (step 8: `LayerInputs`)

```cpp
// The residual stream of one token stream through the layers: the current
// hidden state, the closed attention-residual blocks and, on loop passes > 0,
// the bank of the previous pass. Replaces cur / blocks / prelude / bank /
// bank_out in every builder.
class Inkling2LayerInputs {
public:
    explicit Inkling2LayerInputs(ggml_tensor * cur);                              // fresh: no blocks
    Inkling2LayerInputs(ggml_tensor * cur, std::vector<ggml_tensor *> blocks);    // resumed from persisted tensors
    Inkling2LayerInputs(ggml_tensor * cur, std::vector<ggml_tensor *> blocks,     // a later pass resumed from the ring
                        std::vector<ggml_tensor *> bank, ggml_tensor * bank_out);

    ggml_tensor * cur() const;
    void          set_cur(ggml_tensor * t);
    const std::vector<ggml_tensor *> & blocks() const;
    void close_block(ggml_tensor * block_input);  // at ip % attn_res_block == 0

    // Loop schedule: snapshot at the first core visit; at a later pass, the
    // bank is the blocks after prelude + 1, bank_out = cur, then reset to the snapshot.
    void mark_prelude_end();
    void start_later_pass();
    const std::vector<ggml_tensor *> * bank() const;  // nullptr on pass 0
    ggml_tensor *                      bank_out() const;
    size_t                             n_prelude_blocks() const;

private:
    ggml_tensor *              cur_;              // borrows: graph tensors throughout
    std::vector<ggml_tensor *> blocks_;
    ggml_tensor *              prelude_ = nullptr;
    std::vector<ggml_tensor *> prelude_blocks_;
    std::vector<ggml_tensor *> bank_;
    ggml_tensor *              bank_out_ = nullptr;
    bool                       later_    = false;
};
```

The `has_later` gate of the tree core ([inkling2/inkling2_2dsd_graph.cpp:340-342](https://github.com/dartsoer-netizen/LuciRust/blob/332c8c276aacdb88dcdda3b8224295432946318c/server/src/inkling2/inkling2_2dsd_graph.cpp#L340-L342)) becomes the choice of constructor. That is the same data, so the same graph.

### 3.2 `inkling2_input_mix.h`: attention-residual mix and loop controller

```cpp
// Which controller kernels a builder uses; fixed for a whole graph.
enum class Inkling2CtrlKernels {
    Target,  // pre_down fused when Q8_0 && T <= 16 && n_embd % 32 == 0; gf_blend + batched norm when Q8_0, ne0 == 64, T <= 16
    Tree,    // pre_down fused when step.mode.fused_loop_ctrl && Q8_0 && T <= 32; post flagged when step.in.flags
    Plain,   // wavefront and prefill planes: unfused ops only
};

struct Inkling2AttnInputs {  // as today (inkling2/inkling2_2dsd_graph.cpp:57-61)
    ggml_tensor * qkv[3]   = {};
    ggml_tensor * messages = nullptr;  // [n_embd, 4, T] on loop passes > 0
    bool          same_qkv = false;
};

class Inkling2InputMix {
public:
    Inkling2InputMix(const Inkling2StepCtx & step, const Inkling2Weights & w, Inkling2CtrlKernels kernels);
    Inkling2AttnInputs attention(int ip, const Inkling2LayerInputs & io) const;                   // was build_attn_qkv_inputs
    ggml_tensor *      ffn(int ip, ggml_tensor * x, const Inkling2LayerInputs & io,
                           ggml_tensor * messages) const;                                         // was build_ffn_input
private:
    const Inkling2StepCtx & step_;    // borrows
    const Inkling2Weights & w_;       // borrows
    Inkling2CtrlKernels     kernels_;
};
```

There are three controller copies today: [inkling2/inkling2_graph.cpp:186-238](https://github.com/dartsoer-netizen/LuciRust/blob/332c8c276aacdb88dcdda3b8224295432946318c/server/src/inkling2/inkling2_graph.cpp#L186-L238) and [inkling2/inkling2_graph.cpp:323-347](https://github.com/dartsoer-netizen/LuciRust/blob/332c8c276aacdb88dcdda3b8224295432946318c/server/src/inkling2/inkling2_graph.cpp#L323-L347) (target), [inkling2/inkling2_2dsd_graph.cpp:63-168](https://github.com/dartsoer-netizen/LuciRust/blob/332c8c276aacdb88dcdda3b8224295432946318c/server/src/inkling2/inkling2_2dsd_graph.cpp#L63-L168) (tree and prefill planes), and [inkling2/inkling2_graph.cpp:1099-1130](https://github.com/dartsoer-netizen/LuciRust/blob/332c8c276aacdb88dcdda3b8224295432946318c/server/src/inkling2/inkling2_graph.cpp#L1099-L1130) and [inkling2/inkling2_graph.cpp:1185-1197](https://github.com/dartsoer-netizen/LuciRust/blob/332c8c276aacdb88dcdda3b8224295432946318c/server/src/inkling2/inkling2_graph.cpp#L1185-L1197) (wavefront). The thresholds differ per copy, so `Inkling2CtrlKernels` keeps each one exactly.

### 3.3 `inkling2_attention.h`: conv, relative table, KV write, attention

```cpp
// Where one layer's K/V go; chosen per graph.
struct Inkling2KvTarget {
    enum class Kind {
        Cache,         // k_cache[il] / v_cache[il], conv_state live -> conv_state or conv_ring (verify)
        FusedSwaCache, // the same, fused K+V write (SWA, no dyn taps, T <= 8)
        SplitKv,       // local + remote halves; dual GPU, today's code moved verbatim (§7, decision 1)
        Plane,         // tree.prefix_* plane view, conv plane view
        Tree,          // tree_k/v, tree_conv, meta rows (m_stride = 11 + path_b)
    };
    Kind          kind;
    ggml_tensor * k = nullptr, * v = nullptr;
    ggml_tensor * conv_live = nullptr, * conv_dst = nullptr;
    int           write_mode = 1;
};

class Inkling2Attention {
public:
    // Picks the KV kind for layer (ip, il) from step.mode, the layer's SWA and dyn-tap
    // weights and the cache; this replaces the if-chains at inkling2/inkling2_graph.cpp:264-308.
    Inkling2Attention(const Inkling2StepCtx & step, const Inkling2Weights & w, Inkling2Cache & cache, int ip, int il);
    // Q/R clip + relative table, conv + KV write, inline relative attention. Returns the pre-wo output.
    ggml_tensor * build(const Inkling2AttnProj & proj) const;
    // Output projection + attention post-conv (+ residual), closing a block when ip starts one.
    ggml_tensor * post(ggml_tensor * attn_out, Inkling2LayerInputs & io) const;
private:
    const Inkling2StepCtx & step_;  // borrows
    const Inkling2Weights & w_;     // borrows
    const Inkling2Layer &   L_;     // borrows
    Inkling2KvTarget        kv_;
    int                     ip_;
};
```

### 3.4 `inkling2_moe.h`: router, experts, post-conv

```cpp
struct Inkling2MoePolicy {
    enum class Router { Plain, FusedQ8, FusedQ8Split };  // inkling2/inkling2_graph.cpp:354-380
    enum class Exec   { Local, HotColdSplit };          // HotColdSplit: dual GPU, moved verbatim (§7, decision 1)
    Router router;
    Exec   exec;
    bool   fused_sum_post_conv;  // T == 1 fused masked-sum + sconv_add; tree: subop 42 always
    bool   prefetch;             // LUCE_INKLING2_PREFETCH, read at the same point of the build as today (§7, decision 2)
    static Inkling2MoePolicy target(const Inkling2Weights & w, const Inkling2Layer & L, const Inkling2StepMode & m);
    static Inkling2MoePolicy tree(const Inkling2Weights & w, const Inkling2Layer & L, const Inkling2StepMode & m);
    static Inkling2MoePolicy prefill();  // plain router, local, combine_shared (build_prefill_moe)
};

class Inkling2Moe {
public:
    Inkling2Moe(const Inkling2StepCtx & step, const Inkling2Weights & w, int ip, Inkling2MoePolicy policy);
    // Routed experts of x; with post-conv: + ffn post-conv + residual ffn_inp. Cold-side nodes go to step.graph.expert_nodes.
    ggml_tensor * build(ggml_tensor * x, ggml_tensor * ffn_inp, const Inkling2KvTarget & conv) const;
    ggml_tensor * experts_only(ggml_tensor * x, int T) const;  // wavefront: batched over streams, post-conv per stream
private:
    const Inkling2StepCtx & step_;   // borrows
    const Inkling2Weights & w_;      // borrows
    const Inkling2Layer &   L_;      // borrows
    Inkling2MoePolicy       policy_;
};
```

### 3.5 `inkling2_layer_block.h`: one physical layer from the blocks

```cpp
struct Inkling2LayerPolicy {
    Inkling2CtrlKernels ctrl;
    // MoE policy and KV kind are derived per layer by Inkling2Moe / Inkling2Attention.
};

class Inkling2LayerBlock {
public:
    Inkling2LayerBlock(const Inkling2StepCtx & step, const Inkling2Weights & w, Inkling2Cache & cache,
                       Inkling2LayerPolicy policy);
    // A whole layer on one stream: mix, projections, attention, post, FFN mix, MoE.
    void build(int ip, int il, Inkling2LayerInputs & io) const;
    // The phases the wavefront core batches over streams (§3.8).
    Inkling2AttnInputs attn_inputs(int ip, const Inkling2LayerInputs & io) const;
    const Inkling2InputMix & mix() const;
private:
    const Inkling2StepCtx & step_;   // borrows
    const Inkling2Weights & w_;      // borrows
    Inkling2Cache &         cache_;  // borrows
    Inkling2InputMix        mix_;    // owns (value)
    Inkling2LayerPolicy     policy_;
};
```

### 3.6 `inkling2_layer_schedule.h`: layer visitor (step 9)

```cpp
// One visit of the loop schedule (w.schedule): physical layer, KV slot, pass, and
// what happens before it (prelude snapshot, pass start).
struct Inkling2Visit {
    int  index;              // v
    int  ip, il, pass;
    bool first_core;         // w.is_loop && v == w.core_start
    bool starts_later_pass;  // core, pass > 0, pass changed
};

enum class Inkling2LayerRange { All, Prelude, Core, Coda };

// Calls on_visit for each visit of range in order. A template, not an interface:
// the callers are lambdas in the graph builders.
template <class F>
void inkling2_visit_layers(const Inkling2Weights & w, Inkling2LayerRange range, F && on_visit);
```

### 3.7 `inkling2_taps.h`: DSpark and 2DSD taps

```cpp
// Records the hidden state entering selected layers. The index is a visit
// index (DSpark target_layer_ids) or a physical layer (2DSD feature_layers).
class Inkling2TapCapture {
public:
    explicit Inkling2TapCapture(std::vector<int> tap_indices);  // empty: capture nothing
    void          observe(int index, ggml_tensor * cur);         // last write wins, as today
    ggml_tensor * tap(size_t i) const;
    // [n_embd, 4, T]: taps 0..2 and out_norm, marked output (inkling2/inkling2_graph.cpp:460-470).
    ggml_tensor * pack_dspark(GraphDraft & g, ggml_tensor * out_norm, int64_t n_embd, int T) const;
private:
    std::vector<int>           indices_;
    std::vector<ggml_tensor *> taps_;   // borrows: graph tensors
};
```

### 3.8 `inkling2_wavefront.h`: plan, ring, stage cache, stream batch

```cpp
struct Inkling2Stream { int chunk_idx, ring_slot, pass, len, pos, tok_off; };

// The 3-pass wavefront: at step s, pass p works on chunk s - p (pass 2 first).
class Inkling2WavefrontPlan {
public:
    Inkling2WavefrontPlan(const ChunkPlan & chunks, int n_passes);  // n_passes == 3
    int n_steps() const;                                            // M + 2
    std::vector<Inkling2Stream> streams(int step) const;
    bool all_full(const std::vector<Inkling2Stream> & s) const;     // cache_s2 condition
    const ChunkPlan & chunks() const;
private:
    const ChunkPlan & chunks_;  // borrows
    int               n_passes_;
};

// Concat / slice over the streams of one core step.
class Inkling2StreamBatch {
public:
    Inkling2StreamBatch(ggml_context * c, const std::vector<Inkling2Stream> & streams);
    ggml_tensor * concat(ggml_tensor * const * per_stream) const;  // concat_tokens
    ggml_tensor * slice(ggml_tensor * batched, int si) const;      // one stream: batched itself (no view node)
    int n() const;
    int total_tokens() const;
private:
    ggml_context *                      c_;        // borrows
    const std::vector<Inkling2Stream> & streams_;  // borrows
};

// Per-chunk persistent state; State is Inkling2TargetChunk or Inkling2TreeChunk,
// each a named view over a DeviceTensors plus its block/bank counts.
template <class State>
class Inkling2ChunkRing {
public:
    Inkling2ChunkRing(ggml_backend_t backend, const Inkling2Weights & w);
    // The slot's state for a chunk of len tokens; reallocated only when len changes,
    // so ring tensors persist across steps exactly as today. nullptr if allocation fails.
    State * ensure(int slot, int len);
    State & at(int slot);
private:
    ggml_backend_t                          backend_;  // borrows
    const Inkling2Weights &                 w_;        // borrows
    std::array<std::unique_ptr<State>, 3>   slots_;    // owns
};

struct Inkling2TargetChunk {   // inkling2/inkling2_graph.cpp:760-772
    static std::unique_ptr<Inkling2TargetChunk> create(ggml_backend_t b, const Inkling2Weights & w, int len);
    std::unique_ptr<DeviceTensors> mem;  // owns: prelude_cur, cur, blocks[4], bank[2], taps[3] in this order
    ggml_tensor * prelude_cur, * cur, * blocks[4], * bank[2], * taps[3];  // borrow: in mem
    int n_prelude_blocks = 0, n_blocks = 0, n_bank = 0, len = 0;
};
// Inkling2TreeChunk: the same for inkling2/inkling2_2dsd_graph.cpp:960-974.

// A stage graph and the inputs a replay rewrites.
struct Inkling2StageGraph {
    std::unique_ptr<GraphSession> session;  // owns
    std::vector<ggml_tensor *>    inputs;   // borrows: tok/pos/meta per stream, in the session's context
    std::array<int, 3>            n_bank{}, n_blocks{};  // the ring counts a replay restores (core stage)
    ggml_tensor *                 taps_out = nullptr;    // borrows (coda stage)
};

// Stage graphs kept across wavefront steps, one per step % 3.
class Inkling2StageCache {
public:
    Inkling2StageGraph * find(int slot);                     // nullptr: build
    Inkling2StageGraph & keep(int slot, Inkling2StageGraph g);
    void                 clear();                            // free_s1 / free_s2 / free_s3
private:
    std::array<std::unique_ptr<Inkling2StageGraph>, 3> slots_;  // owns
};
```

### 3.9 `inkling2_lm_head.h`, `inkling2_draft.h`

```cpp
struct Inkling2LmOut { ggml_tensor * logits = nullptr; ggml_tensor * greedy = nullptr; };

class Inkling2LmHead {
public:
    // Split rows (head on target, tail on expert) when mode.use_split && output_tail && rows <= 8: dual GPU, moved verbatim (§7, decision 1).
    Inkling2LmHead(const Inkling2StepCtx & step, const Inkling2Weights & w);
    // Last row only when last_row_only; softcap slice; argmax; both marked output.
    Inkling2LmOut build(GraphDraft & g, ggml_tensor * out_norm, bool last_row_only) const;
private:
    const Inkling2StepCtx & step_;  // borrows
    const Inkling2Weights & w_;     // borrows
    bool                    split_rows_;
};

ggml_tensor * inkling2_output_norm(const Inkling2StepCtx & step, const Inkling2Weights & w,
                                   const Inkling2LayerInputs & io);

// Draft weights of one layer, the same fields in DSpark and 2DSD layers.
struct Inkling2DraftLayerWeights {
    ggml_tensor * inp_norm, * wqkv, * q_norm, * k_norm, * wo, * post_norm, * w_gate_up, * w_down;  // borrows
};
struct Inkling2DraftShape { int n_head, n_head_kv, head_dim; float rms_eps, rope_theta; };

class Inkling2DraftKvWriter {   // inkling2/inkling2_graph.cpp:1543-1559, inkling2/inkling2_2dsd_draft.cpp:55-78
public:
    Inkling2DraftKvWriter(ggml_tensor * w_kv, ggml_tensor * k_norm, Inkling2DraftShape s);  // w_kv: [H, 2*kv]
    std::pair<ggml_tensor *, ggml_tensor *> write(ggml_context * c, ggml_tensor * ctx_h, ggml_tensor * rope_pos,
                                                  ggml_tensor * write_pos, ggml_tensor * k_cache,
                                                  ggml_tensor * v_cache) const;  // the set_rows results
private:
    ggml_tensor *      w_kv_;    // borrows
    ggml_tensor *      k_norm_;  // borrows
    Inkling2DraftShape s_;
};

class Inkling2DraftLayer {      // inkling2/inkling2_graph.cpp:1675-1708, inkling2/inkling2_2dsd_draft.cpp:262-296
public:
    Inkling2DraftLayer(Inkling2DraftLayerWeights lw, Inkling2DraftShape s, int64_t kv_span);
    ggml_tensor * build(ggml_context * c, ggml_tensor * x, ggml_tensor * pos, ggml_tensor * wpos,
                        ggml_tensor * k_base, ggml_tensor * v_base, ggml_tensor * mask) const;
private:
    Inkling2DraftLayerWeights lw_;
    Inkling2DraftShape        s_;
    int64_t                   kv_span_;
};
```

The two KV-writer copies do not build quite the same nodes. DSpark builds `ggml_mul_mat(L.wkv_ctx, ctx_h)` directly; 2DSD builds a `ggml_view_2d` of `wqkv` first. `Inkling2DraftKvWriter` keeps this by taking `w_kv` from the caller: the 2DSD caller creates the view in the same place as today.

### 3.10 Input upload

`upload_kv_meta(ggml_tensor * meta, int pos0, int kv_len)` (the `{pos0, kv_len, 0, kv_len}` format) and `Inkling2TargetInputs` (tokens, pos, meta, plus `meta_l` / `meta_r` for split-KV) are free functions and a plain struct in `inkling2_inputs.h`. Positions use `upload_positions`.

### 3.11 `inkling2_attn_proj.h`: attention projections as a `Linear` configuration (step 6d)

```cpp
// Parts in this order: Q, Gate, R, Sink, K, V, k_dyn, v_dyn; input slots 0,0,0,0,1,2,1,2.
// Alternative 0: QKVGRS over parts 0-5 (SWA, built only when all six share a type).
// Alternative 1: group QGRS over parts 0-3, split order Q, Gate, R, Sink;
//                group {K|k_dyn, V|v_dyn}, both packs or neither, split order K, V, k_dyn, v_dyn.
LinearWeights inkling2_attn_weights(const Inkling2Weights & w, const Inkling2Layer & L);

class Inkling2AttnProj {
public:
    // inputs: Q / K / V inputs [n_embd, T]; same_qkv as today (LinearRequest::same_input).
    Inkling2AttnProj(ggml_context * c, const LinearWeights & lw, ggml_tensor * const inputs[3], bool same_qkv);
    ggml_tensor * q() const;    // and gate(), r(), sink(), k(), v(), k_dyn(), v_dyn()
    // Tokens [tok_off, tok_off + len) of every projection (wavefront streams); null stays null.
    Inkling2AttnProj tokens(ggml_context * c, int tok_off, int len) const;
private:
    std::array<ggml_tensor *, 8> out_;  // borrows: graph tensors in c
};
```

- This configuration reproduces today's choices exactly ([inkling2/inkling2_attn_proj.cpp:18-97](https://github.com/dartsoer-netizen/LuciRust/blob/332c8c276aacdb88dcdda3b8224295432946318c/server/src/inkling2/inkling2_attn_proj.cpp#L18-L97)):
  - QKVGRS needs the pack and `same_qkv`;
  - QGRS needs only its pack;
  - the global K/V pair needs both `wk_dyn` and `wv_dyn`;
  - the split order is `wk`, `wv`, `attn_k_conv_proj`, `attn_v_conv_proj`, as in `project_kv`.
- Packs are `PackSource::Copy`: the loader concatenates equal-type parts ([inkling2/inkling2_loader.cpp:700-722](https://github.com/dartsoer-netizen/LuciRust/blob/332c8c276aacdb88dcdda3b8224295432946318c/server/src/inkling2/inkling2_loader.cpp#L700-L722)). The loader does not change.
- Row offsets come from each part's `ne[1]` instead of `Inkling2AttnProj::Rows` (head counts). The loader sizes the packs from the same `ne[1]`, so the offsets agree with today's for every GGUF that loads correctly. `LinearWeights` asserts it. The fingerprint `mixed` scenarios (#1114) cover the split path, and the `fused` scenarios cover the packs.
- `inkling2_attn_weights` builds eight parts and a few packs per layer per graph build. It is built where `Inkling2AttnProj` is constructed today (six sites), and the cost is a few small vectors. Caching it per layer would need loader storage, which is out of scope.

### 3.12 `inkling2_graph_helpers.h`: `Inkling2BatchedRms` (step 6d)

```cpp
// The batched RMS op: F32 x and gain, unit inner stride, matching width, gain [H] or [H, B].
class Inkling2BatchedRms final : public RmsNormKernel {
public:
    bool          accepts(const ggml_tensor * x, const ggml_tensor * gain) const override;  // the guard at inkling2_graph_helpers.h:17-20
    ggml_tensor * build(ggml_context * c, ggml_tensor * x, ggml_tensor * gain, float eps) const override; // op, then reshape_2d if ne[2] == 1
};
const Inkling2BatchedRms & inkling2_batched_rms();  // a function-local static; stateless

// Unchanged signature, so its ~30 call sites stay as they are:
inline ggml_tensor * rms_norm_w(ggml_context * c, ggml_tensor * x, ggml_tensor * w, float eps) {
    return RmsNorm(w, { eps, /*promote_f32=*/false }, &inkling2_batched_rms())(c, x);
}
```

The drafts' explicit `ggml_mul(ggml_rms_norm(...))` sites ([inkling2/inkling2_graph.cpp:1550](https://github.com/dartsoer-netizen/LuciRust/blob/332c8c276aacdb88dcdda3b8224295432946318c/server/src/inkling2/inkling2_graph.cpp#L1550), [inkling2/inkling2_graph.cpp:1683-1684](https://github.com/dartsoer-netizen/LuciRust/blob/332c8c276aacdb88dcdda3b8224295432946318c/server/src/inkling2/inkling2_graph.cpp#L1683-L1684), [inkling2/inkling2_2dsd_draft.cpp:64](https://github.com/dartsoer-netizen/LuciRust/blob/332c8c276aacdb88dcdda3b8224295432946318c/server/src/inkling2/inkling2_2dsd_draft.cpp#L64), [inkling2/inkling2_2dsd_draft.cpp:270-271](https://github.com/dartsoer-netizen/LuciRust/blob/332c8c276aacdb88dcdda3b8224295432946318c/server/src/inkling2/inkling2_2dsd_draft.cpp#L270-L271)) become `RmsNorm(gain, { eps, false })` with no fused kernel. They never take the batched op today, so their nodes do not change. The two direct `rms_norm_batched` calls inside the loop-controller fusions ([inkling2/inkling2_graph.cpp:230](https://github.com/dartsoer-netizen/LuciRust/blob/332c8c276aacdb88dcdda3b8224295432946318c/server/src/inkling2/inkling2_graph.cpp#L230), [inkling2/inkling2_graph.cpp:342](https://github.com/dartsoer-netizen/LuciRust/blob/332c8c276aacdb88dcdda3b8224295432946318c/server/src/inkling2/inkling2_graph.cpp#L342)) stay: they pass a blended tensor that the guard was never applied to.


## 4. Target shape of each function in scope

The pseudocode uses the modules above, and error handling is RAII. "Lines" is the expected length of the function body after the change. Every helper the pseudocode introduces is listed under it with its length.

### `inkling2_prefill_wavefront`: 728 → ~25

```cpp
Inkling2ForwardOut inkling2_prefill_wavefront(backend, w, cache, tokens, n_tokens, pos0, chunk_size, opt) {
    Inkling2ForwardOut out;
    if (!w.is_loop || w.n_passes != 3 || chunk_size < 32 || n_tokens < chunk_size * 2) return out;
    ScopedCudaGraphOverrides no_graphs(/*disable_graphs=*/true);
    const ChunkPlan chunks(n_tokens, chunk_size, pos0);
    Inkling2TargetWavefront wf(backend, w, cache, chunks, opt);   // ring, 3 stage caches, DSpark store slot
    for (int step = 0; step < wf.plan().n_steps(); ++step) {
        if (!wf.prelude(step, tokens)) return out;   // stage 1: cached replay or build
        if (!wf.core(step))            return out;   // stage 2
        if (!wf.coda(step, out))       return out;   // stage 3 (+ LM head on the last chunk, taps commit)
    }
    out.ok = true;
    return out;   // ring and stage graphs freed by ~Inkling2TargetWavefront in the order free_ring uses
}
```

| Helper (class `Inkling2TargetWavefront`, `inkling2_wavefront.cpp`) | Lines |
|---|---|
| `prelude`: replay if cached, else `build_prelude_graph` + run + keep or drop; `free_s1` at step M-1 | ~35 |
| `build_prelude_graph`: embed, prelude layers through `Inkling2LayerBlock`, persist cur/blocks/tap 0 | ~30 |
| `core`: streams, replay (restore counts) or `build_core_graph` + allocate (gallocr or expert split) + run | ~45 |
| `build_core_graph`: per layer `core_layer`, then `persist_streams` | ~25 |
| `core_layer`: per-stream inputs, `concat` + `Inkling2AttnProj`, per-stream attention, batched wo, per-stream FFN mix, batched MoE, per-stream post-conv | ~60 |
| `persist_streams`: cur, bank / blocks, taps per stream | ~25 |
| `coda`: replay or build, taps commit, LM-head read on the last chunk, `cur_pos` | ~45 |
| `build_coda_graph`: coda layers, output norm, taps pack, LM head or `out_norm` expand | ~35 |

### `build_inkling2_target_graph`: 481 → ~40

```cpp
static std::unique_ptr<Inkling2TargetGraph> build_inkling2_target_graph(backend, w, cache, const Inkling2StepMode & mode) {
    auto g = std::make_unique<GraphDraft>(backend, GraphBudget{ 16384, 16 << 20 });
    std::vector<ggml_tensor *> expert_nodes;
    const Inkling2TargetInputs in = Inkling2TargetInputs::create(*g, mode);    // tokens, pos, meta (+ l/r)
    const Inkling2StepCtx step{ { g->ctx(), g->gf(), &expert_nodes }, in.step_inputs(), 0, mode };
    Inkling2LayerInputs io(embed_tokens(step, w, in.tokens));
    Inkling2TapCapture taps(mode.capture_taps ? dspark_tap_visits(w) : std::vector<int>{});
    const Inkling2LayerBlock block(step, w, cache, { Inkling2CtrlKernels::Target });
    inkling2_visit_layers(w, Inkling2LayerRange::All, [&](const Inkling2Visit & v) {
        if (v.first_core)        io.mark_prelude_end();
        if (v.starts_later_pass) io.start_later_pass();
        taps.observe(v.index, io.cur());
        block.build(v.ip, v.il, io);
    });
    ggml_tensor * out_norm = inkling2_output_norm(step, w, io);
    ggml_tensor * taps_out = mode.capture_taps ? taps.pack_dspark(*g, out_norm, w.n_embd, mode.n_tokens) : nullptr;
    const Inkling2LmOut lm = Inkling2LmHead(step, w).build(*g, out_norm, !mode.verify && mode.n_tokens > 1);
    auto session = allocate_target_session(std::move(g), backend, w, cache, mode, expert_nodes);
    if (!session) return nullptr;
    return std::make_unique<Inkling2TargetGraph>(std::move(session), in, lm, taps_out, mode);
}
```

Helper: `allocate_target_session` (~20), which uses the expert split when split and nodes exist, otherwise gallocr, and keeps the existing `fprintf` messages. The prefetch call stays inside `Inkling2Moe` at the same graph position ([inkling2/inkling2_graph.cpp:421-424](https://github.com/dartsoer-netizen/LuciRust/blob/332c8c276aacdb88dcdda3b8224295432946318c/server/src/inkling2/inkling2_graph.cpp#L421-L424)).

### `inkling2_2dsd_prefill_wavefront`: 381 → ~30

```cpp
bool inkling2_2dsd_prefill_wavefront(backend, w, cache, tokens, n_tokens, pos0, chunk_size, int32_t & greedy) {
    if (!w.twodsd.loaded || !cache.tree.active || n_tokens <= 0) return false;
    if (n_tokens <= chunk_size || !w.is_loop || w.n_passes != 3)
        return inkling2_2dsd_prefill_chunk(backend, w, cache, tokens, n_tokens, pos0, true, greedy);
    const ChunkPlan chunks(n_tokens, chunk_size, pos0);
    Inkling2TreeWavefront wf(backend, w, cache, chunks);   // ring of Inkling2TreeChunk; one-shot graphs only
    for (int step = 0; step < wf.plan().n_steps(); ++step) {
        if (step < chunks.size() && !wf.prelude(step, tokens)) return false;
        const auto streams = wf.plan().streams(step);
        if (streams.empty()) continue;
        if (!wf.core(streams) || !wf.coda(streams, greedy)) return false;
    }
    cache.tree.prefix_len = pos0 + n_tokens;
    cache.cur_pos = pos0 + n_tokens;
    return true;
}
```

Helpers: `prelude` ~30, `core` ~25 (it shares `core_layer`'s shape with the target, but with `Plane` KV and `Inkling2MoePolicy::prefill()`), `core_layer` ~45, `persist_streams` ~25, `coda` ~45. The target and 2DSD cores differ in KV target, MoE policy, controller kernels and persist layout. A common template `wavefront_core_layer<Policy>` is possible and saves ~40 lines; it is **unclear** whether that reads better than two functions.

### `inkling2_2dsd_draft_batch`: 253 → ~40

```cpp
bool inkling2_2dsd_draft_batch(backend, w, cache, requests, out) {
    out.clear();
    if (!w.twodsd.loaded || !cache.tree.active || requests.empty() || w.twodsd.vocab_size < 1024) return false;
    if (requests.size() > 8) return draft_in_batches_of_8(backend, w, cache, requests, out);
    const Inkling2DraftBuckets b = Inkling2DraftBuckets::of(requests, cache.tree);   // L_b, S_b, kv_span; fails on span > 16 / overflow
    if (!b.ok) return false;
    auto & slot = cache.tree.draft_graphs[b.key()];
    if (!slot && !(slot = build_2dsd_draft_graph(backend, w, cache.tree, b))) return false;
    upload_2dsd_draft_inputs(*slot, requests, cache.tree, b);
    if (slot->session->compute() != GGML_STATUS_SUCCESS) return false;
    read_2dsd_draft_outputs(*slot, b, (int) requests.size(), out);
    return true;
}
```

Helpers: `build_2dsd_draft_graph` ~50 (span KV via `Inkling2DraftKvWriter`, block input, `Inkling2DraftLayer` × n_layer, gather, base logits, Markov chain, confidence), `upload_2dsd_draft_inputs` ~40, `read_2dsd_draft_outputs` ~12. `draft_graphs` becomes `std::map<key, std::unique_ptr<Inkling2TwoDSDDraftGraph>>`.

### `inkling2_dspark_draft`: 175 → ~30

```cpp
bool inkling2_dspark_draft(backend, w, cache, anchor_token, anchor_pos, n_draft, out_tokens, max_draft) {
    out_tokens.clear();
    if (!w.dspark.loaded || n_draft <= 0 || w.dspark.block_size != 8) return false;
    const Inkling2DSparkDraftKey k = dspark_draft_key(w, cache, anchor_pos, n_draft, max_draft);   // n_spec, build_n_spec, kv_span, slot
    if (!k.ok) return false;
    auto & slot = cache.dspark_ws.draft_slots[k.slot];
    if (!slot || !slot->matches(k)) {
        slot = build_dspark_draft_graph(backend, w, cache, k);   // nullptr: alloc failed (message kept)
        if (!slot) return false;
    }
    upload_positions(slot->pos, anchor_pos, 8);
    ggml_backend_tensor_set(slot->anchor, &anchor_token, 0, sizeof(anchor_token));
    if (slot->session->compute() != GGML_STATUS_SUCCESS) return false;
    int32_t ids[8] = {};
    ggml_backend_tensor_get(slot->out_all, ids, 0, (size_t) k.build_n_spec * sizeof(int32_t));
    out_tokens.assign(ids, ids + k.n_spec);
    return true;
}
```

Helpers: `build_dspark_draft_graph` ~45 (inputs, on-device masks, `Inkling2DraftLayer` × n_layer, final norm, base logits, RNN context, zero-state memset), `build_dspark_markov_chain` ~25.

### Functions of 113–154 lines

| Function | Now | After | Shape |
|---|---|---|---|
| `build_phase_graph` | 154 | ~30 | Draft, phase inputs, step context, then `build_tree_prelude` (~20), `build_tree_core` (~35) or `build_tree_coda` (~35), then allocate (gallocr or expert split). |
| `inkling2_forward` | 150 | ~35 | As shown below. Helpers: `forward_mode` ~15, `run_target_graph` ~20 (compute, expert-GPU hold, HIP graphs off for one-shots), `read_logits_or_candidates` ~30 (the cached top-candidate graph becomes a `GraphSession`). |
| `build_tree_layer` | 132 | ~20 | `mix.attention`, `Inkling2AttnProj`, `Inkling2Attention(Tree).build` and `.post`, `mix.ffn`, `Inkling2Moe(tree)` with the subop-42 join. |
| `inkling2_2dsd_prefill_chunk` | 118 | ~45 | Draft; prelude through `Inkling2LayerBlock` on plane 0; per pass, core on `step.at_plane(pass)` with `Inkling2LayerInputs` bank; coda on the last pass with the clone op; `TailDrafterKv`; last-greedy; `GraphSession::allocate` + compute. Ends with one `return` and no manual frees. |
| `dspark_commit_taps_impl` | 113 | ~35 | Last-tap copy; slot `find` or `build_dspark_store_graph` (~30, `Inkling2DraftKvWriter` per layer); taps slice copy; `upload_positions`; compute async for owned slots, sync for an external slot, HIP graphs off for one-shots. |

```cpp
Inkling2ForwardOut inkling2_forward(backend, w, cache, tokens, n_tokens, pos0, const Inkling2ForwardOptions & opt) {
    Inkling2ForwardOut out;
    if (n_tokens <= 0 || pos0 < 0 || pos0 + n_tokens > cache.max_ctx) return out;
    const Inkling2StepMode mode = forward_mode(w, cache, n_tokens, pos0, opt);
    std::unique_ptr<Inkling2TargetGraph> one_shot;
    std::unique_ptr<Inkling2TargetGraph> * slot = cache.target_graph_slot(mode, &one_shot);  // decode_ws, verify_ws[n] or one_shot
    if (!*slot || !(*slot)->matches(mode)) {
        *slot = build_inkling2_target_graph(backend, w, cache, mode);
        if (!*slot) return out;
    }
    Inkling2TargetGraph & g = **slot;
    g.upload(tokens, pos0, cache.remote_split_pos);
    if (!run_target_graph(g, w, /*one_shot=*/slot == &one_shot)) return out;
    out.greedy = g.read_greedy();
    out.logits_dev = slot == &one_shot ? nullptr : g.lm.logits;
    read_logits_or_candidates(backend, w, g, slot == &one_shot, opt, out);
    if (!mode.verify && mode.capture_taps && g.taps_out)
        inkling2_dspark_commit_taps(backend, w, cache, g.taps_out, pos0, n_tokens);
    if (!mode.verify) cache.cur_pos = pos0 + n_tokens;
    out.ok = true;
    return out;
}
```

**Expected maximum after step 9:** the longest functions are `core_layer` (~60 lines) and the 2DSD `core_layer` (~45 lines). That meets the ≤ 80 target, and nothing exceeds 100. The estimates are not measured, and `core_layer` is the one most likely to grow past them.

## 5. Implementation order

Every step and sub-step keeps all 28 fingerprint scenarios byte-identical, with no `--update`. "GPU check" means a run on the R9700 (`HIP_VISIBLE_DEVICES=0`) with `GGML_HIP_GRAPHS` on and off, because the step changes how graphs are cached, freed or captured. The fingerprint does not see that: it records each compute, so a replayed graph and a rebuilt one look the same.

| Step | Content | Modules | Fingerprint risk to watch | GPU check |
|---|---|---|---|---|
| **6a** | Shared helpers with CPU tests, no users yet | `ChunkPlan`, `upload_positions`, `DeviceTensors`, `concat_tokens` | n/a | No |
| **6b** | Inkling2 adopts the helpers: chunk plans, position uploads, `upload_kv_meta`, stream concat | §2.3–2.5, §3.10, `Inkling2StreamBatch` | Concat order; the one-stream `slice` returns the tensor itself (no view node) | No |
| **6d** | `RmsNorm` and `Linear` in `common/blocks` with CPU tests (every `LinearPlan` choice, pack validation, `RmsNorm` with and without a fused kernel and promotion). Inkling2 adopts both: `rms_norm_w` delegates to `RmsNorm`, the draft norm sites use it, `Inkling2AttnProj` becomes a `Linear` configuration. | §2.7, §2.8, §3.11, §3.12 | Projection node order: each packed product followed by its views, split products in `project_kv` order (`wk`, `wv`, then the conv projections). The `mixed` fixtures (#1114) cover the split path, the `fused` fixtures the packs. | No |
| **6c** | Ring slots become `Inkling2ChunkRing<…>` over `DeviceTensors` | §3.8 ring | Ring tensors get their positional leaf names from the first graph that reads them; reallocate only when `len` changes, as today | Yes (persistent buffers outlive graphs) |
| **7a** | Single-GPU blocks: `Inkling2InputMix`, `Inkling2Attention` (Cache, FusedSwaCache, Plane, Tree), `Inkling2Moe` (Local), `Inkling2LmHead` (no split), `Inkling2TapCapture`; builders call them | §3.2–3.5, 3.7, 3.9 | Node order inside each layer: blocks must build nodes in today's order. Check the `fused` and `mixed` fixtures. | No |
| **7b** | Draft blocks: `Inkling2DraftKvWriter`, `Inkling2DraftLayer`; DSpark and 2DSD draft builders and the store and prefix-store graphs | §3.9 | DSpark builds `mul_mat(wkv_ctx)`, 2DSD builds `view(wqkv)` first | No |
| **8a** | `Inkling2LayerInputs` replaces cur / blocks / bank / bank_out | §3.1 | Bank slicing (`prelude_blocks + 1`) | No |
| **8b** | `GraphDraft` / `GraphSession` in `common/graph` with a CPU test (allocation failure, both variants on CPU) | §2.1 | n/a | No |
| **8c** | Inkling2 one-shot graphs move to `GraphSession`: 2DSD prefill chunk, 2DSD wavefront stages, DSpark commit one-shot, forward temp workspace | §2.1 | Context budget per graph must stay the same (node capacity) | Yes (retire and free order) |
| **8d** | Inkling2 cached graphs move to `std::unique_ptr` entries holding a `GraphSession`: workspace structs in `inkling2_cache.h`, `phase_graphs`, `draft_graphs`, stores, top-candidate sampler | §2.1, §2.9 | None expected | Yes (cached replay and captures) |
| **8e** | Target wavefront stage cache: `Inkling2StageCache`, `Inkling2TargetWavefront` | §3.8 | Graph build order across steps | Yes (cached-or-one-shot drop points) |
| **9a** | Layer visitor in the target graph, 2DSD prefill chunk, tree phases | §3.6 | Pass-start and prelude-snapshot timing | No |
| **9b** | Wavefront stages on the visitor and blocks; final split to ≤ 80 lines | §4 | Whole-wavefront scenarios (`wavefront_2/3/6streams`, `2dsd_prefill_wavefront`) | Yes (the stage graphs are rebuilt by new code) |

Order constraints:
- 6a comes before 6b and 6c. 6d needs nothing from 6a–6c and can come at any point before 7a.
- 7a comes after 6d, because `Inkling2Attention::build` takes the new `Inkling2AttnProj`.
- 7a comes before 8a, because `Inkling2LayerInputs` threads through the blocks.
- 8b comes before 8c–8e.
- 8e needs 6c, 7a and 8a.
- 9b comes last.
- Dual-GPU code (§7, decision 1): no step redesigns it. When code moves into a block, the split branches inside it (`SplitKv`, the hot/cold MoE split, LM head split rows, scheduler pinning) move with it verbatim. The fingerprint does not cover them, so each step that moves one states that it was moved without change. A diff review shows this; no dual-GPU run is planned.

## 6. Adoption plan for other backends

This is input for the shared-blocks track after step 9; no backend changes now. Each adoption needs that backend's own graph fingerprint test first (the `luce_test_support` harness, `server/test/README.md`). None of these backends has one today.

| Shared module | Backends that should adopt it | What it replaces there | Size of the change | Prerequisite |
|---|---|---|---|---|
| `GraphDraft` / `GraphSession` | Qwen3, Gemma4, Laguna; later the one-shots in `moe_hybrid_ffn_eval.cpp` and DeepSeek4 | Qwen3: 7 one-shot blocks ([qwen3/qwen3_backend.cpp:168-376](https://github.com/dartsoer-netizen/LuciRust/blob/332c8c276aacdb88dcdda3b8224295432946318c/server/src/qwen3/qwen3_backend.cpp#L168-L376) and others). Gemma4 / Laguna: split projection ([gemma4/gemma4_graph.cpp:554-615](https://github.com/dartsoer-netizen/LuciRust/blob/332c8c276aacdb88dcdda3b8224295432946318c/server/src/gemma4/gemma4_graph.cpp#L554-L615), [laguna/laguna_target_graph.cpp:1074-1130](https://github.com/dartsoer-netizen/LuciRust/blob/332c8c276aacdb88dcdda3b8224295432946318c/server/src/laguna/laguna_target_graph.cpp#L1074-L1130)) and step graphs. `moe_hybrid_ffn_eval.cpp`: [common/moe_hybrid_ffn_eval.cpp:464-537](https://github.com/dartsoer-netizen/LuciRust/blob/332c8c276aacdb88dcdda3b8224295432946318c/server/src/common/moe_hybrid_ffn_eval.cpp#L464-L537), [common/moe_hybrid_ffn_eval.cpp:596-666](https://github.com/dartsoer-netizen/LuciRust/blob/332c8c276aacdb88dcdda3b8224295432946318c/server/src/common/moe_hybrid_ffn_eval.cpp#L596-L666) | Qwen3 ~-80 lines; Gemma4 / Laguna ~-30 each; `moe_hybrid` medium | A fingerprint for Qwen3, Gemma4 or Laguna. For `moe_hybrid` also a task that may change shared hybrid code. Gemma4's default graph size (§2.1). |
| `DeviceTensors` | DeepSeek4; Qwen4Exp and Qwen35 caches after a check | DeepSeek4 state, staging and residual sets ([deepseek4/deepseek4_graph.cpp:9203-9222](https://github.com/dartsoer-netizen/LuciRust/blob/332c8c276aacdb88dcdda3b8224295432946318c/server/src/deepseek4/deepseek4_graph.cpp#L9203-L9222), [deepseek4/deepseek4_graph.cpp:10688-10698](https://github.com/dartsoer-netizen/LuciRust/blob/332c8c276aacdb88dcdda3b8224295432946318c/server/src/deepseek4/deepseek4_graph.cpp#L10688-L10698), [deepseek4/deepseek4_graph.cpp:12898-12906](https://github.com/dartsoer-netizen/LuciRust/blob/332c8c276aacdb88dcdda3b8224295432946318c/server/src/deepseek4/deepseek4_graph.cpp#L12898-L12906)); 9 `alloc_ctx_tensors` sites in `deepseek4_graph.cpp`, 16 in `qwen35_target_graph.cpp` (not checked one by one) | DeepSeek4 small (3 sites); others unclear | DeepSeek4 fingerprint |
| `ChunkPlan` | Qwen3, Laguna, Qwen35MoE, Qwen35 layer split, Gemma4 layer split | The loops at [qwen3/qwen3_backend.cpp:389-391](https://github.com/dartsoer-netizen/LuciRust/blob/332c8c276aacdb88dcdda3b8224295432946318c/server/src/qwen3/qwen3_backend.cpp#L389-L391), [laguna/laguna_backend.cpp:2708-2716](https://github.com/dartsoer-netizen/LuciRust/blob/332c8c276aacdb88dcdda3b8224295432946318c/server/src/laguna/laguna_backend.cpp#L2708-L2716), [qwen35moe/qwen35moe_backend.cpp:929-936](https://github.com/dartsoer-netizen/LuciRust/blob/332c8c276aacdb88dcdda3b8224295432946318c/server/src/qwen35moe/qwen35moe_backend.cpp#L929-L936), [qwen35/layer_split_forward.cpp:295-296](https://github.com/dartsoer-netizen/LuciRust/blob/332c8c276aacdb88dcdda3b8224295432946318c/server/src/qwen35/layer_split_forward.cpp#L295-L296), [gemma4/gemma4_layer_split_adapter.cpp:617](https://github.com/dartsoer-netizen/LuciRust/blob/332c8c276aacdb88dcdda3b8224295432946318c/server/src/gemma4/gemma4_layer_split_adapter.cpp#L617) | A few lines each | None for the arithmetic; a fingerprint if the loop body moves |
| `upload_positions` | Qwen3, Gemma4, Laguna, DFlash draft ([common/dflash/dflash_draft_ipc_daemon.cpp:207](https://github.com/dartsoer-netizen/LuciRust/blob/332c8c276aacdb88dcdda3b8224295432946318c/server/src/common/dflash/dflash_draft_ipc_daemon.cpp#L207)) | The iota-and-upload blocks listed in §1 | 3–4 lines each | None (host-side only, no graph change) |
| `concat_tokens` | Qwen4Exp batched MTP and slot attention | [qwen4exp/qwen4exp_graph.cpp:3754-3758](https://github.com/dartsoer-netizen/LuciRust/blob/332c8c276aacdb88dcdda3b8224295432946318c/server/src/qwen4exp/qwen4exp_graph.cpp#L3754-L3758), [qwen4exp/qwen4exp_graph.cpp:1695](https://github.com/dartsoer-netizen/LuciRust/blob/332c8c276aacdb88dcdda3b8224295432946318c/server/src/qwen4exp/qwen4exp_graph.cpp#L1695) | Small, but node order may change (§2.5) | Qwen4Exp fingerprint |
| `RmsNorm` | Gemma4, Laguna, Qwen35 / Qwen35MoE / BailingMoE3 | The three `*_rms_norm_mul` functions (§2.7); call sites unchanged | 4 lines each | That backend's fingerprint (the body swap must give the same nodes) |
| `Linear` | Laguna, Qwen35; later Qwen4Exp alias stacks | Laguna QK and shared gate/up (§2.8); Qwen35 gate/up stack. `check_pack` replaces the pairing checks in the Laguna and Qwen35 loaders ([laguna/laguna_target_loader.cpp:440-475](https://github.com/dartsoer-netizen/LuciRust/blob/332c8c276aacdb88dcdda3b8224295432946318c/server/src/laguna/laguna_target_loader.cpp#L440-L475), [qwen35/gguf_target_loader.cpp:763-783](https://github.com/dartsoer-netizen/LuciRust/blob/332c8c276aacdb88dcdda3b8224295432946318c/server/src/qwen35/gguf_target_loader.cpp#L763-L783)), and later in the Inkling2 loader | Laguna ~-20 lines; Qwen35 small | A Laguna or Qwen35 fingerprint; for `check_pack` also a task that may change the loader |
| `expert_split.h` | Qwen4Exp | `qwen4exp_pin_split` and the `split_scheduler` body | ~-35 lines | Qwen4Exp fingerprint, plus a dual-GPU run, because the split path is not on a single-GPU fingerprint |

## 7. Decisions and open points

Decisions from the review of PR #11:

1. **Dual-GPU code.** There is no dual-GPU step. Split branches move verbatim inside the blocks when the code around them moves; nothing is redesigned. `expert_split.h` is for a later Qwen4Exp adoption only (§6).
2. **`LUCE_INKLING2_*` env reads** stay at the same point of each graph build as today. The file or function that holds a read may change with the code (`DYNAMIC_SPLIT`, `PREFETCH`, `DUAL_PREFILL`, `SPLIT_T1`, `DSPARK_TOPK`).
3. **Steps.** The plan of record is kept outside the repository; §5 uses its step names.
4. **Survey.** [`shared_blocks_survey.md`](shared_blocks_survey.md) lands on `main` with this document.
5. **`GraphArena` and `tensor_views.h`** may be extended: this refactor created them.

Open points, not verified:

- Gemma4's default graph size against `GraphBudget` (§2.1).
- The cost of shared-allocator re-binding (§2.9).
- Whether the `host` backend may be null in `pin_expert_split` (§2.6).
- The `core_layer` length estimate (§4).
- Whether Gemma4's plain norms promote (§2.7).
- Whether the target wavefront's three projection inputs can be one pointer (§2.8).
- Whether Qwen35's gate/up views match `row_view_2d` byte for byte (§2.8).

## 8. Data and blocks contract

This section fixes how model data reaches the blocks. It applies to every model that moves to `common/blocks`; Inkling2 is the first. Links in this section open [main 55b3bb7](https://github.com/dartsoer-netizen/LuciRust/tree/55b3bb7e3c511db031eccd50cd7d6ac7b8629687/server/src).

### 8.1 Values in `common/core`

Plain values with private fields and const accessors. They carry no tensors, and none of them names a model.

| Value | Holds |
|---|---|
| `Vocab` | vocabulary size, special token ids |
| `AttentionShape` | query heads, KV heads, head dim, rotary dims, sliding window, norm eps |
| `MoeShape` | expert count, experts used, expert FFN width, routing scale |
| `ModelDims` | embedding width, layer count, dense FFN width, output norm eps |

The loader builds them from GGUF metadata. Eps is read from GGUF (`attention.layer_norm_rms_epsilon` and its peers), never from a constant. Today the default is a constant in the struct, and the GGUF read falls back to it: [inkling2/inkling2_internal.h:351](https://github.com/dartsoer-netizen/LuciRust/blob/55b3bb7e3c511db031eccd50cd7d6ac7b8629687/server/src/inkling2/inkling2_internal.h#L351), [inkling2/inkling2_loader.cpp:455](https://github.com/dartsoer-netizen/LuciRust/blob/55b3bb7e3c511db031eccd50cd7d6ac7b8629687/server/src/inkling2/inkling2_loader.cpp#L455). Decision for the loader step (weights and loader, after the state and backend steps), not taken now: a missing eps key becomes a load error. Before taking it, that step checks that every GGUF in use carries the eps keys.

### 8.2 Weight views in `common/blocks`

`NormWeights`, `AttentionProjections`, `GateWeights`, `RouterWeights`, `ExpertWeights`, `HeadWeights`.

- A view is a value. It holds borrowed `ggml_tensor *` handles, whose lifetime is the loader's buffers, and exposes them only through const accessors.
- The model's layer class returns views by value (`Inkling2Layer::attention()` → `AttentionProjections`). The view is the only way a block sees a weight.
- Whether a tensor is present is a strategy fixed at construction: a namespace-scope `enum class` such as `RouterBias::None` / `RouterBias::Additive`, not a nullable accessor. A view never returns a null handle.
- A view's constructor checks shapes against the values in §8.1.

### 8.3 Blocks

A block takes a view and the §8.1 values at construction and performs one operation (`RmsNorm`, `Linear`, `GatedAttentionOutput`, …). Which variant it runs (fused or split, biased or not) is fixed in the constructor. Graph code calls the block's operation and reads no field of a view, a layer or a weights struct.

### 8.4 Per model

| Class | Owns | Surface |
|---|---|---|
| `<Model>Loader` | the weight buffers and the GGUF context | `std::optional<<Model>Weights> load()`, `error()` |
| `<Model>Weights` | the layers and the §8.1 values | const accessors, `layer(i)` |
| `<Model>Layer` | nothing: borrowed handles, all private | one view accessor per block input |
| `<Model>LayerBlocks` | the blocks of one layer | built once per layer, after load; used by every graph |

Today `Inkling2Layer` and `Inkling2Weights` are structs with public tensor fields that graph code reads directly ([inkling2/inkling2_internal.h:31](https://github.com/dartsoer-netizen/LuciRust/blob/55b3bb7e3c511db031eccd50cd7d6ac7b8629687/server/src/inkling2/inkling2_internal.h#L31), [inkling2/inkling2_internal.h:288](https://github.com/dartsoer-netizen/LuciRust/blob/55b3bb7e3c511db031eccd50cd7d6ac7b8629687/server/src/inkling2/inkling2_internal.h#L288)).

### 8.5 Same name is not same meaning

A view is chosen by what the tensor does, not by its GGUF name.

| Tensor | Model | Meaning |
|---|---|---|
| `wqkv_gate` | Inkling2 | full-width `[n_embd, Hq*D]` attention output gate, applied as a sigmoid inside `attn_split_combine` ([inkling2/inkling2_internal.h:45](https://github.com/dartsoer-netizen/LuciRust/blob/55b3bb7e3c511db031eccd50cd7d6ac7b8629687/server/src/inkling2/inkling2_internal.h#L45)) |
| `wqkv_gate` | qwen35 | the full-width DeltaNet `z` projection, applied as `silu(z)` in the gated output norm ([qwen35/qwen35_target_graph.cpp:2346-2364](https://github.com/dartsoer-netizen/LuciRust/blob/55b3bb7e3c511db031eccd50cd7d6ac7b8629687/server/src/qwen35/qwen35_target_graph.cpp#L2346-L2364)). The sigmoid attention gate there comes from the packed Q ([qwen35/qwen35_target_graph.cpp:1533](https://github.com/dartsoer-netizen/LuciRust/blob/55b3bb7e3c511db031eccd50cd7d6ac7b8629687/server/src/qwen35/qwen35_target_graph.cpp#L1533)) |
| `wqkv_gate` | laguna | per-head softplus gate `[n_embd, n_head]`, broadcast over head dim ([laguna/laguna_internal.h:53-55](https://github.com/dartsoer-netizen/LuciRust/blob/55b3bb7e3c511db031eccd50cd7d6ac7b8629687/server/src/laguna/laguna_internal.h#L53-L55)) |

Inkling2 and laguna map to `GateWeights` with different activation and width strategies. The qwen35 tensor is not an attention gate: it belongs to the DeltaNet output norm.

### 8.6 The wavefront as one owning object

Today the target wavefront keeps its state in function locals: the ring, three arrays of stage slots, each with a `built` flag, the DSpark store slot, and `free_s1` / `free_s2` / `free_s3` / `free_ring` lambdas that reset them ([inkling2/inkling2_graph.cpp:755-800](https://github.com/dartsoer-netizen/LuciRust/blob/55b3bb7e3c511db031eccd50cd7d6ac7b8629687/server/src/inkling2/inkling2_graph.cpp#L755-L800)).

Target: one `Inkling2TargetWavefront` object owns the ring, the three stage caches and the DSpark store slot.
- Member order fixes release order: members are destroyed in reverse declaration order, so the stage caches and the store slot are declared after the ring and go first, as the comment at [inkling2/inkling2_graph.cpp:755](https://github.com/dartsoer-netizen/LuciRust/blob/55b3bb7e3c511db031eccd50cd7d6ac7b8629687/server/src/inkling2/inkling2_graph.cpp#L755) requires today.
- A stage exists or it does not: `std::optional<Stage>` (or an empty cache entry), never a `built` flag next to a half-filled struct.
- Dropping a stage is destroying it. No `free_*` lambdas.

## 9. Findings about the old code

What the old Inkling2 code does that `new/` has to cover. Links open main 55b3bb7.

- **Schedule.** `loop.count` in the GGUF sets the number of passes ([inkling2/inkling2_loader.cpp:470](https://github.com/dartsoer-netizen/LuciRust/blob/55b3bb7e3c511db031eccd50cd7d6ac7b8629687/server/src/inkling2/inkling2_loader.cpp#L470)); the non-loop architecture has one visit per layer. 48 visits is the case of 24 layers and 3 passes: 6 + 3 × 12 + 6.
- **Tree state.** The tree has 60 planes, not 48: 6 + 3 × 12 + 3 × 6, because the last 6 layers run once per readout depth ([inkling2/inkling2_cache.cpp:194](https://github.com/dartsoer-netizen/LuciRust/blob/55b3bb7e3c511db031eccd50cd7d6ac7b8629687/server/src/inkling2/inkling2_cache.cpp#L194)).
- **Shared KV.** With a 2DSD drafter the linear slots are views into the tree's planes, so the linear fallback costs no extra VRAM ([inkling2/inkling2_cache.cpp:237](https://github.com/dartsoer-netizen/LuciRust/blob/55b3bb7e3c511db031eccd50cd7d6ac7b8629687/server/src/inkling2/inkling2_cache.cpp#L237)). The choice between the two is made per request ([inkling2/inkling2_backend.cpp:719](https://github.com/dartsoer-netizen/LuciRust/blob/55b3bb7e3c511db031eccd50cd7d6ac7b8629687/server/src/inkling2/inkling2_backend.cpp#L719)).
- **Cache lifetime.** The cache is built at load and only reset between requests ([inkling2/inkling2_cache.cpp:359](https://github.com/dartsoer-netizen/LuciRust/blob/55b3bb7e3c511db031eccd50cd7d6ac7b8629687/server/src/inkling2/inkling2_cache.cpp#L359)). Compiled graphs hold the addresses of its tensors, so they survive from one request to the next.
- **Several compiled graphs.** Decode, one per verify width 2–8 ([inkling2/inkling2_cache.h:242](https://github.com/dartsoer-netizen/LuciRust/blob/55b3bb7e3c511db031eccd50cd7d6ac7b8629687/server/src/inkling2/inkling2_cache.h#L242)), the draft graphs, and the tree phases by bucket.
- **Wavefront prefill.** One core layer runs over up to three chunks at once ([inkling2/inkling2_graph.cpp:1037](https://github.com/dartsoer-netizen/LuciRust/blob/55b3bb7e3c511db031eccd50cd7d6ac7b8629687/server/src/inkling2/inkling2_graph.cpp#L1037)). Projections, output projection and experts are batched; attention and the convolutions run per chunk, each with its own state.
- **Six copies of the layer:** [inkling2/inkling2_graph.cpp:141](https://github.com/dartsoer-netizen/LuciRust/blob/55b3bb7e3c511db031eccd50cd7d6ac7b8629687/server/src/inkling2/inkling2_graph.cpp#L141), [inkling2/inkling2_graph.cpp:807](https://github.com/dartsoer-netizen/LuciRust/blob/55b3bb7e3c511db031eccd50cd7d6ac7b8629687/server/src/inkling2/inkling2_graph.cpp#L807), [inkling2/inkling2_graph.cpp:1037](https://github.com/dartsoer-netizen/LuciRust/blob/55b3bb7e3c511db031eccd50cd7d6ac7b8629687/server/src/inkling2/inkling2_graph.cpp#L1037), [inkling2/inkling2_2dsd_graph.cpp:226](https://github.com/dartsoer-netizen/LuciRust/blob/55b3bb7e3c511db031eccd50cd7d6ac7b8629687/server/src/inkling2/inkling2_2dsd_graph.cpp#L226), [inkling2/inkling2_2dsd_graph.cpp:316](https://github.com/dartsoer-netizen/LuciRust/blob/55b3bb7e3c511db031eccd50cd7d6ac7b8629687/server/src/inkling2/inkling2_2dsd_graph.cpp#L316), [inkling2/inkling2_2dsd_graph.cpp:1056](https://github.com/dartsoer-netizen/LuciRust/blob/55b3bb7e3c511db031eccd50cd7d6ac7b8629687/server/src/inkling2/inkling2_2dsd_graph.cpp#L1056). They pick kernels at different token counts: the fused loop controller runs up to T = 16 in the target graph ([inkling2/inkling2_graph.cpp:227](https://github.com/dartsoer-netizen/LuciRust/blob/55b3bb7e3c511db031eccd50cd7d6ac7b8629687/server/src/inkling2/inkling2_graph.cpp#L227)) and up to T = 32 in the tree ([inkling2/inkling2_2dsd_graph.cpp:126](https://github.com/dartsoer-netizen/LuciRust/blob/55b3bb7e3c511db031eccd50cd7d6ac7b8629687/server/src/inkling2/inkling2_2dsd_graph.cpp#L126)). A byte-identical graph has to keep each choice.
- **Fused experts and convolution.** One kernel at T = 1 ([inkling2/inkling2_graph.cpp:363](https://github.com/dartsoer-netizen/LuciRust/blob/55b3bb7e3c511db031eccd50cd7d6ac7b8629687/server/src/inkling2/inkling2_graph.cpp#L363)) and always in the tree.
- **Dual GPU** is the first default profile of both Inkling2 model cards. The fingerprint test does not cover it.
- **HIP graph capture** gives 7–8% of decode speed: 81.4 against 75.5 tok/s after a 16K prompt, 76.3 against 71.2 after 32K (Inkling 2 table in the [root README](../../../README.md)).
