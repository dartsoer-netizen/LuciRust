# Decisions

What was decided for `new/`, and why. Open decisions are in [status.md](status.md#open-decisions).

- **`new/` is written from scratch.** No code is moved or copied from `server/`; it is only read for facts. Two things are copied: ggml, and the recorded graph fixtures.
- **ggml is copied as is** (2026-12-29). `new/deps/llama.cpp/` holds `ggml/`, `LICENSE` and `VENDOR.md`, byte for byte as in `server/deps/llama.cpp/` (last ggml change there: `c1250339`). It also holds the kernels of the Inkling2 fused operations (`ggml-cuda/inkling2-ops.cu`); `ops/` calls them through ggml. The two copies do not follow each other: a fix in one has to be taken into the other on purpose. `new/hip_compat/` holds two small headers that ggml needs for HIP.
- **The new engine is a separate program**, written in Rust (2026-12-29, was open decision 1). `luce_server` does not call it. It uses the engine through a small C interface, see "The program" in [architecture.md](architecture.md). It takes token ids, so no task up to now needs a tokenizer.
- **Step times live outside the `Workspace`** (2026-12-29), so they survive parking, as in the old engine.
- **The drafter sees every step, prefill included** (2026-12-29). Its context KV, the convolution ring and the tree node features are part of `KvStorage`.
- **2DSD is deferred** (2026-12-29), tasks 13 and 14. In the reference run it gave 27–48 tok/s, plain decoding 72–92 and DSpark 63–113 (gfx1201, IQ3_S, six prompts). The architecture keeps its place for it. No code for the tree is written until then.
- **The wavefront comes before DSpark** (2026-12-29). Every `decode_*`, `prefill_*` and `wavefront_*` scenario also holds the graphs that write the DSpark context KV. Tasks 8 and 12 therefore compare only the target graphs, and these scenarios match completely from task 11 on. For 2DSD the order is the other way: its prefill graphs already use drafter weights, so its loader comes first.
- **Interfaces appear with their second implementation.** Until then there is one plain class: `Prefill` becomes an interface in task 12, `Draft` in 11, `LayerState` in 13, `Decoder` in 14.

What the old engine does that `new/` has to cover is listed in section 9 of the [old Inkling2 plan](../../server/docs/refactor/inkling2_target_design.md), with links to the code. The plan itself is superseded.
