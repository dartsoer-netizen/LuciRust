// What a graph may write, see the probes in CMakeLists.txt.
#include <luci/graph/graph.h>

namespace {

[[maybe_unused]] void write(luci::Graph & graph, const luci::StoredTensor & weight,
                            const luci::StateTensor & state, const luci::Tensor & values) {
#if defined(LUCI_PROBE_STATE)
    graph.expand(values.copy_to(graph.use(state)));
    graph.expand(values.set_rows_of(graph.use(state), values));
    static_cast<void>(weight);
#elif defined(LUCI_PROBE_COPY_TO_WEIGHT)
    graph.expand(values.copy_to(graph.use(weight)));
    static_cast<void>(state);
#elif defined(LUCI_PROBE_SET_ROWS_OF_WEIGHT)
    graph.expand(values.set_rows_of(graph.use(weight), values));
    static_cast<void>(state);
#elif defined(LUCI_PROBE_WEIGHT_AS_STATE)
    graph.expand(values.copy_to(luci::WritableTensor(graph.use(weight))));
    static_cast<void>(state);
#endif
}

}  // namespace
