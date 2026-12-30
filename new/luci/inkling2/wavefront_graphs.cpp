#include <luci/inkling2/wavefront_graphs.h>

#include <luci/inkling2/layer_run.h>
#include <luci/inkling2/step_results.h>
#include <luci/inkling2/stream.h>
#include <luci/inkling2/target_graph.h>
#include <luci/inkling2/target_step.h>

#include <string>

namespace luci::inkling2 {

Result<WavefrontLayout> WavefrontChunk::layout() const {
    Result<WavefrontLayout> layout = WavefrontLayout::of(model_);
    if (!layout) {
        return layout;
    }
    const std::int64_t most = TargetGraph::most_tokens(model_.config(), kv_.size());
    if (const std::int64_t tokens = buffers_.tokens(); tokens > most) {
        return Error("a step takes 1 to " + std::to_string(most) + " tokens, not " +
                     std::to_string(tokens));
    }
    if (!taps_.ascend_below(layout->last_layers().first())) {
        return Error("the tap visits of a wavefront must ascend and be before the last layers");
    }
    if (buffers_.hidden().shape().size(Axis::x) != model_.config().size(Size::embedding) ||
        buffers_.blocks().size() != layout->blocks()) {
        return Error("the buffers of the chunk are not those of this model");
    }
    return layout;
}

Result<StepGraph> FirstLayersGraph::build(Backend & backend) const {
    const Result<WavefrontLayout> layout = chunk_.layout();
    if (!layout) {
        return layout.error();
    }
    const Visits visits = layout->first_layers();
    const ChunkBuffers & buffers = chunk_.buffers();
    Graph graph(LayerRun::capacity(visits.size()), KernelsOn::gpu_only);
    TargetStep step(graph, chunk_.model().config(), buffers.tokens());
    const Tensor ids = graph.input(Shape(step.tokens()), ElementType::i32);
    Stream stream(chunk_.model().embed(step, ids));
    const std::vector<Tensor> taps = LayerRun(chunk_.model(), chunk_.kv())
                                         .run(step, stream, visits, chunk_.taps().visits());
    // The order of expansion is the order of the nodes.
    graph.expand(stream.hidden().copy_to(graph.use(buffers.first_hidden())));
    graph.expand(stream.hidden().copy_to(graph.use(buffers.hidden())));
    std::size_t block = 0;
    for (const Tensor & pushed : stream.blocks().first(layout->first_blocks())) {
        graph.expand(pushed.copy_to(graph.use(buffers.blocks().at(block++))));
    }
    for (std::size_t i = 0; i < taps.size(); ++i) {
        graph.expand(taps.at(i).copy_to(graph.use(buffers.taps().at(i))));
    }
    StepInputTensors inputs{{StepInput::ids, ids},
                            {StepInput::positions, step.positions()},
                            {StepInput::meta, step.meta()}};
    return StepGraph::compile(backend, std::move(graph), std::move(inputs), {});
}

Result<StepGraph> LastLayersGraph::build(Backend & backend) const {
    const Result<WavefrontLayout> layout = chunk_.layout();
    if (!layout) {
        return layout.error();
    }
    const Visits visits = layout->last_layers();
    const ChunkBuffers & buffers = chunk_.buffers();
    Graph graph(LayerRun::capacity(visits.size()), KernelsOn::gpu_only);
    TargetStep step(graph, chunk_.model().config(), buffers.tokens());
    Stream stream(graph.use(buffers.hidden()).tensor());
    for (const PersistentTensor & block : buffers.blocks()) {
        stream.push_block(graph.use(block).tensor());
    }
    // The taps are all before these layers, see WavefrontChunk::layout.
    LayerRun(chunk_.model(), chunk_.kv()).run(step, stream, visits, {});
    const Tensor hidden = chunk_.model().head().norm(step, stream);
    std::vector<Tensor> taps;
    for (const PersistentTensor & tap : buffers.taps()) {
        taps.push_back(graph.use(tap).tensor());
    }
    StepResultTensors results;
    StepResults added(graph, results);
    added.add_taps(std::move(taps), hidden, step.tokens());
    if (place_ == ChunkPlace::last) {
        added.add_logits(chunk_.model().head(), step, hidden);
    }
    StepInputTensors inputs{{StepInput::positions, step.positions()},
                            {StepInput::meta, step.meta()}};
    return StepGraph::compile(backend, std::move(graph), std::move(inputs), std::move(results));
}

}  // namespace luci::inkling2
