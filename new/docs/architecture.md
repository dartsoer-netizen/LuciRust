# Architecture

`new` runs LLMs on AMD GPUs through ggml. Its first model is Inkling2. `old` is today's `server/`. This page shows the target shape; `status.md` says which parts exist today, and `spec/inkling2.md` says what the model must compute.

## The model computes

Weights and formulas. Nothing here changes after loading.

```mermaid
classDiagram
  direction LR
  Inkling2Model *-- LoopSchedule
  Inkling2Model *-- "24" Layer
  Inkling2Model *-- Head
  Layer *-- InputMix
  Layer *-- Attention
  Layer *-- Experts
  Experts *-- "1..2" ExpertBank
  Layer ..> "1..3" Stream : runs
  Layer ..> LayerState : reads and writes
  LayerState <|-- LinearState
  LayerState <|-- TreeState
```

Planned, not in the code yet: `LayerState` as an interface and `TreeState`; the code has only `LinearState`.

- `LoopSchedule`: the order of layers, built from the file's metadata; a model without a loop is one pass. It gives two layouts: 48 states for a plain sequence, 60 for a tree, where the last 6 layers run at three depths.
- `Layer`: one step of the network. It takes one or several `Stream`s, each with the `LayerState` of its visit, and joins their tokens for the heavy matrix products.
- `Stream`: the tokens of one chunk on their way through the schedule: hidden state, earlier blocks and loop messages. It makes all visits, so it does not own a `LayerState`: each visit has its own. Decode has one stream, wavefront prefill up to three.
- `LayerState`: KV and convolution state of one visit. It is a view into `KvStorage`: it gives the tensors to read and write, owns no memory and computes nothing.
- `ExpertBank`: expert weights on one GPU. The second bank is the second GPU.

## The decoder generates

```mermaid
classDiagram
  direction LR
  Engine *-- Backend
  Engine *-- "0..1" LoadedModel
  LoadedModel *-- Inkling2Model
  LoadedModel *-- Workspace
  Engine *-- "many" Snapshot
  Workspace *-- KvStorage
  Workspace *-- GraphCache
  GraphCache *-- "many" CompiledGraph
  Decoder --> Engine : borrows
  Decoder *-- Prefill
  Prefill ..> Draft : feeds
  Prefill <|-- ChunkedPrefill
  Prefill <|-- WavefrontPrefill
  Decoder <|-- LinearDecoder
  Decoder <|-- TreeDecoder
  LinearDecoder *-- Draft
  Draft <|-- NoDraft
  Draft <|-- DSparkDraft
  TreeDecoder *-- TwoDsdDraft
```

Planned, not in the code yet: `Decoder`, `Prefill` and `Draft` as interfaces (today `LinearDecoder` and a chunked `Prefill` are plain classes), `WavefrontPrefill`, the drafts, `TreeDecoder`, `Snapshot`, step times and parking, so the `0..1` (today `Engine` always holds a `LoadedModel`).

- `Engine`: the top object. It owns the `Backend`, the `LoadedModel`, the snapshots and the measured step times. It has no `LoadedModel` while it is parked.
- `LoadedModel`: the model with its drafter and the `Workspace`, always complete. Destruction goes `Workspace`, model, `Backend`, because compiled graphs point at KV and weights, and all of them need the device.
- `Workspace`: lives as long as the loaded model. It owns all device memory that changes and the compiled graphs.
- `KvStorage`: allocated once, for a plain sequence or for a tree. In the tree layout a plain sequence uses the same memory: its 48 states are 48 of the 60. It also holds what the drafter and verification need: the drafter's context KV, the ring of convolution states for going back after rejected tokens, and the features of the tree nodes.
- `GraphCache`: compiled graphs by key. The key holds everything that changes the graph, and each kind of step has its own key fields: for the target model the number of tokens, streams, wanted outputs, taps and the split between GPUs; for the DSpark draft the number of drafted tokens and the used KV length, rounded up to a bucket; for a tree phase the rounded row count and path length, and whether later rows follow. A key with a missing field would silently run the wrong graph, so a test changes every field and expects a new build. No caller takes a graph from the cache: it gives its work to `with_graph` or `with_target_graph`, and the owner of the graph runs that work on it. Only graphs of steps that repeat are kept. Today that is one token and a full chunk; the verification steps of DSpark must join them (task 11 in `status.md`). The last chunk of a prompt can have any length, and each length would keep its own device memory, so the graph of a partial chunk is built for one run and freed after it.
- `Decoder`: one conversation. It is chosen per request, holds the position and the tree nodes, and borrows the `Engine`. One conversation at a time: a new decoder ends that of the earlier one.
- `Draft`: guesses tokens ahead; the model then verifies them. Drafter weights are separate immutable models, not part of `Inkling2Model`.
- `Prefill` and the drafter: the drafter keeps its own context, so it must see every token, the prompt included. `Draft` receives the result of every step; `Prefill` passes it on after each chunk. For a tree the drafter's weights are part of the prefill graph itself, so the `TreeDecoder` builds its `Prefill` together with `TwoDsdDraft`.
- Kind of prefill: whether a prompt goes in plain chunks or as a wavefront depends on the prompt (`old`: a wavefront from two chunks on). So it is chosen per prompt, not when the decoder is made.
- Sampling: no class picks the next token yet. `c_api/` returns the greedy token. This is open decision 3 in `status.md`.

A snapshot is a copy of `KvStorage` at the current position. It cannot be taken at any earlier one: convolution state and sliding-window KV exist only for the current position (the ring for rejected tokens goes back a few tokens only). Snapshots are open decision 2 in `status.md`. For parking the `Engine` destroys the `LoadedModel` and loads a new one later. Snapshots and step times stay in the `Engine`.

## Who owns what

Down to the ggml objects, for what exists today. Each object has one owner; there are no cycles.

```
Engine
├─ Backend ─ Device ─ ggml_backend
└─ LoadedModel
   ├─ Inkling2Model
   │  ├─ Config, LoopSchedule
   │  ├─ TensorSet                      embedding weights
   │  ├─ 24 × Layer
   │  │  ├─ InputMix ─ TensorSet
   │  │  ├─ Attention ─ TensorSet
   │  │  └─ Experts ─ TensorSet
   │  │     └─ ExpertBank ─ TensorSet
   │  └─ Head ─ TensorSet
   └─ Workspace
      ├─ KvStorage ─ StateSet           48 states
      └─ GraphCache ─ many × StepGraph
         └─ CompiledGraph
            ├─ Graph ─ Context          nodes
            └─ Allocator                memory of the graph

TensorSet = Context (descriptions) + Buffer (memory)
```

Borrowed, never owned:

- `Tensor`, `StoredTensor` and `StateTensor` are handles into a `Context`. A `StepGraph` holds handles of weights and KV.
- `CompiledGraph` borrows the `Device` of the `Backend`.
- `LinearState` is a view of `KvStorage`, made on request and not kept.
- `TargetGraph`, `TargetStep`, `Stream` and the loader hold references and live only while a graph is built or a file is loaded.

Destruction goes graphs, KV, weights, device. It follows from the order of the members in `Engine`, `LoadedModel` and `Workspace`, so do not reorder them; `engine.test.cpp` observes it.

## Where things are

| Folder | Contents |
|---|---|
| `luci/graph/` | C++ wrapper over ggml: `Tensor`, `Graph`, `CompiledGraph`, `Backend`, `Result`, `Error`, `Recorder`, `WeightFile`, `TensorSet`, `StateSet` |
| `luci/graph/ggml/` | One wrapper per ggml object: `Context`, `ComputeGraph`, `Device`, `Buffer`, `Allocator`, `FileHeader` (GGUF); `Quantizer` wraps ggml's quantization (`Tensor` is the wrapper outside this folder) |
| `luci/inkling2/` | The classes above and the GGUF loader |
| `luci/inkling2/ops/` | Fused GPU operations of this model, written with the wrapper: kernel, shape, sources and parameters of each |
| `luci/c_api/` | The C interface of the engine: `luci.h` and the functions behind it, built as the shared library `libluci` |
| `app/` | The program `luci`, written in Rust. It calls the engine through `luci/c_api/` |
| `deps/llama.cpp/` | ggml, copied as is |
| `tests/inkling2_graphs/` | Compares our graphs with those recorded from `old` |

The tests of a folder are in its subfolder `tests/`: `graph/graph.cpp`, `graph/tests/graph.test.cpp`. Code that only tests use is there too. `luci/testing/` has the small check helper of all tests. `new/tests/` holds what several folders share: the writer of GGUF files (`gguf_writer/`, it knows no model, so the tests of `graph/` use only it), the synthetic model, the comparison of graphs and its own copy of the fixtures, so `old` can be deleted one day.

## The program

```mermaid
flowchart LR
  app["app/ (Rust)"] --> c_api["luci/c_api/"] --> inkling2["luci/inkling2/"]
  c_api --> graph["luci/graph/: Backend, Result"]
```

- The engine runs as a separate program. `luce_server` does not call it.
- `c_api/` only translates: opaque handles for the engine and the conversation, plain numbers and arrays, errors as text. It has no logic, and nothing of ggml, C++ or a model is in its header. No exception leaves it. Its code includes `inkling2/` and, from `graph/`, only `backend.h` and `result.h`.
- `app/` is one crate without external dependencies. One module holds the C declarations and all `unsafe`. Its safe types are `Engine` and `Decoder`, which free their handles in `Drop`. `Decoder` borrows the `Engine` mutably, so the compiler refuses a second conversation at the same time.
- The program takes token ids and prints token ids and speed. There is no tokenizer in `new` yet.

## Invariants

1. **`new` never includes `old`, and `old` never includes `new`.** Includes are written from the root: `<luci/graph/tensor.h>`. No `../`: the compiler would accept it, so CI checks (`.github/ci/check_new_boundary.py`).
2. **ggml is used only through our wrapper.** Only `graph/` sees ggml, and there only `ggml/` and `tensor.cpp` include it (CI checks). Elsewhere `#include <ggml.h>` does not compile, `ops/` included: a fused operation is a node with a kernel number, a shape, sources and parameters, and `graph/` makes it without knowing the model. One test compares the kernel numbers with ggml's. A wrapper never returns its ggml pointer: it lends it to another wrapper for one call.
3. **Dependencies go one way:** `app` → `c_api` → `inkling2` → `ops` → `graph` → ggml. `graph/` knows nothing about models. `c_api` uses `inkling2` and, of `graph/`, `Backend` and `Result`; nothing of ggml.
4. **Models are immutable.** Changing state is in the `Workspace` or in the decoder. Types enforce it: a graph gets a weight (`StoredTensor`) as a `Tensor`, which no operation writes, and a state (`StateTensor`) as a `WritableTensor`, the only target of a write and what `ops/` takes for each source a kernel writes.
5. **KV exists once.** Changing the decoder never allocates or copies KV.
6. **A compiled graph outlives the conversation.** It points at tensors of `KvStorage`, so it is destroyed before them. Fixtures cannot see a needless rebuild, so a test runs two conversations and counts builds: one per kept key, and one for each partial chunk.
7. **HIP graph capture must keep working.** It gives 7-8% of decode speed (Inkling 2 table in the [root README](../../README.md#one-chip-or-another-card): 81.4 against 75.5 tok/s, 76.3 against 71.2). GPU checks run twice: normally and with `GGML_CUDA_DISABLE_GRAPHS=1`.
8. **By default our graph equals the old one byte for byte.** A deliberate difference is listed in the spec with its reason.
9. **Fused operations may cross class boundaries.** One GPU kernel can cover the end of `Experts`, the following convolution and the addition. So `Experts` may return an unfinished result. `Layer` completes it: it builds the fused operation from that result and the tensors that `LayerState` gives.

## Code rules

- Fields are private. If you need another object's field, the method belongs to that object.
- An object is ready after its constructor. No `init()`, no "loaded" flags.
- What can fail returns `Result<T>`: the value or an `Error`, as in Rust. No object stores its last error. A factory is a static method of the class it makes. `std::optional` is only for a value that may normally be missing.
- Abort or throw only for a broken rule inside our own code. What the input, a file or the device can cause is a `Result`. `graph/` aborts through `Require` (`graph/require.h`), `Result` aborts when a missing value or error is read, other places call `std::abort` with the reason beside it, ggml aborts on shapes that do not fit, and `at()` throws `std::out_of_range`. `c_api/` turns an exception into an error text; an abort ends the program. One gap: the CPU device is not refused, and ggml aborts when it computes a fused operation.
- Choose variants in the constructor, not with an `if` on every call. A kernel that depends on the number of tokens is chosen once, when the step is made: a layer does not know that number, and a compiled graph has only one. `enum class` instead of `bool` parameters.
- Resources are freed by destructors only. No raw pointers outside `graph/`, except the handles and arrays of `c_api/`.
- An interface appears with its second implementation, not before. One level of inheritance.
- Short functions.
