#pragma once

#include <luci/graph/shape.h>

#include <ggml.h>

#include <cstdint>
#include <span>

namespace luci::inkling2::ops {

// An Inkling2 node of ggml that has no builder in ggml.h: its kernel is in
// ggml, the node is put together here. Only for the sources of ops/.
class HandMadeNode {
public:
    // A result of `type` and `shape` with the first `dimensions` of it. A source
    // may be null: its kernel then goes without it.
    static HandMadeNode make(ggml_context * context, ggml_inkling2_subop kind, ggml_type type,
                             const Shape & shape, std::span<ggml_tensor * const> sources);

    HandMadeNode & integer(int index, std::int32_t value);
    HandMadeNode & real(int index, float value);
    ggml_tensor * tensor() const { return node_; }

private:
    explicit HandMadeNode(ggml_tensor * node) : node_(node) {}

    ggml_tensor * node_;  // borrowed from the context
};

}  // namespace luci::inkling2::ops
