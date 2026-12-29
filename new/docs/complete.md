# Complete

What is done in `new/`. What comes next is in [status.md](status.md). When a task or a part of one is finished, its row moves here in the same commit. Newest first.

| # | Task | Shown by |
|---|---|---|
| 12, part 1 | The graphs of the first and the last layers of a wavefront prefill (`c2e7d6c8`) | equal to the recorded target graphs, uploads included, in the 8 `wavefront_*` scenarios. Not run on a GPU; four buffer names are not checked until part 2 |
| 10a | C interface `luci/c_api/` and the Rust program `app/` | on the synthetic model the program gives the tokens of `LinearDecoder`; errors arrive as text |
| 9 | `LinearDecoder` with chunked prefill | two conversations build one graph per kept key |
| 8 | `Layer` with its parts, `Head`, the `ops/` they need. Start with `decode_t1` `fused`, then the other token counts, then `mixed` | the target graph matches in 10 scenarios: `decode_*`, `prefill_*` |
| 7 | `Engine`, `Workspace`, `KvStorage`, `GraphCache`, `LinearState` | graphs are destroyed before the KV, the model and the device; a repeated key does not build again; every key field changed on its own builds a new graph |
| 6 | `Inkling2Model`, `LoopSchedule`, GGUF loader | the synthetic model and a real file load; the schedule gives 48 states, and one pass without a loop; the 60 states of the tree come with task 13 |
| 5 | Fixture copy, graph recorder, synthetic model for tests | the recorder writes the fixture format; graphs are compared one by one; a changed graph fails the comparison |
| 4 | `spec/inkling2.md` | every fact names its source; unverified ones are marked |
| 3 | Reference run of the old engine, built with `GGML_HIP_GRAPHS=ON`: `new/tests/reference/inkling2/`, made by `scripts/inkling2_reference.py` | prompts, greedy token ids and speed are saved for no drafter, DSpark and 2DSD |
| 2 | `graph/`: `CompiledGraph`, on the CPU and on the GPU | one compiled graph runs many times without a rebuild; on the GPU the numbers are the same with HIP graph capture on and off, and a log shows that capture ran |
| 1 | First code: `Error`, `Backend`, `Tensor`, `Graph` in `graph/`, with the CMake file that builds them and their tests, `test_new_boundary.py` and a CI job | a small graph computes the right numbers on the CPU; CI rejects an include across the trees and a `../`; `#include <ggml.h>` compiles only in `graph/` |
