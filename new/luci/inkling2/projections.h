#pragma once

#include <luci/graph/tensor.h>

#include <variant>

namespace luci::inkling2 {

// Q, gate, relative features and sink of each token.
class QueryProjection {
public:
    QueryProjection(const Tensor & q, const Tensor & gate, const Tensor & relative,
                    const Tensor & sink)
        : q_(q), gate_(gate), relative_(relative), sink_(sink) {}
    Tensor q() const { return q_; }
    Tensor gate() const { return gate_; }
    Tensor relative() const { return relative_; }
    Tensor sink() const { return sink_; }

private:
    Tensor q_;
    Tensor gate_;
    Tensor relative_;
    Tensor sink_;
};

// K and V of a sliding window layer.
class PlainKeys {
public:
    PlainKeys(const Tensor & k, const Tensor & v) : k_(k), v_(v) {}
    Tensor k() const { return k_; }
    Tensor v() const { return v_; }

private:
    Tensor k_;
    Tensor v_;
};

// K and V of a global layer with their dynamic convolution taps.
class TappedKeys {
public:
    TappedKeys(const Tensor & k, const Tensor & v, const Tensor & k_taps, const Tensor & v_taps)
        : k_(k), v_(v), k_taps_(k_taps), v_taps_(v_taps) {}
    Tensor k() const { return k_; }
    Tensor v() const { return v_; }
    Tensor k_taps() const { return k_taps_; }
    Tensor v_taps() const { return v_taps_; }

private:
    Tensor k_;
    Tensor v_;
    Tensor k_taps_;
    Tensor v_taps_;
};

using ProjectedKeys = std::variant<PlainKeys, TappedKeys>;

class AttentionProjection {
public:
    AttentionProjection(const QueryProjection & queries, const ProjectedKeys & keys)
        : queries_(queries), keys_(keys) {}
    const QueryProjection & queries() const { return queries_; }
    const ProjectedKeys & keys() const { return keys_; }

private:
    QueryProjection queries_;
    ProjectedKeys keys_;
};

}  // namespace luci::inkling2
