#pragma once

#include <luci/graph/stored_tensor.h>
#include <luci/inkling2/attention_input.h>
#include <luci/inkling2/projections.h>
#include <luci/inkling2/target_step.h>

#include <variant>

namespace luci::inkling2 {

// The matrices that give Q, gate, relative features and sink, and, where all
// are joined, K and V. Which of them were loaded depends on the types of the
// file and on the layer (spec section 2).

// One product gives all six. A sliding window layer outside the loop.
class AllJoined {
public:
    explicit AllJoined(const StoredTensor & all) : all_(all) {}

    AttentionProjection project(TargetStep & step, const Tensor & x) const;

private:
    StoredTensor all_;  // wqkvgrs
};

// The same in a core layer, which also has a path for the passes with a loop
// message.
class AllJoinedInCore {
public:
    AllJoinedInCore(const StoredTensor & all, const StoredTensor & queries)
        : all_(all), queries_(queries) {}

    // For an input that Q, K and V share.
    AttentionProjection project(TargetStep & step, const Tensor & x) const {
        return AllJoined(all_).project(step, x);
    }
    // Where K and V have their own input: the other matrices.
    const StoredTensor & queries() const { return queries_; }

private:
    StoredTensor all_;      // wqkvgrs
    StoredTensor queries_;  // wqgrs
};

// One product gives all but K and V.
class QueriesJoined {
public:
    explicit QueriesJoined(const StoredTensor & queries) : queries_(queries) {}

    QueryProjection project(TargetStep & step, const Tensor & x) const;

private:
    StoredTensor queries_;  // wqgrs
};

// The types differ: one product each.
class SeparateQueries {
public:
    SeparateQueries(const StoredTensor & q, const StoredTensor & gate,
                    const StoredTensor & relative, const StoredTensor & sink)
        : q_(q), gate_(gate), relative_(relative), sink_(sink) {}

    const StoredTensor & q() const { return q_; }
    const StoredTensor & gate() const { return gate_; }
    const StoredTensor & relative() const { return relative_; }
    const StoredTensor & sink() const { return sink_; }

private:
    StoredTensor q_;
    StoredTensor gate_;
    StoredTensor relative_;
    StoredTensor sink_;
};

using QueryMatrices =
    std::variant<AllJoined, AllJoinedInCore, QueriesJoined, SeparateQueries>;

// The matrices of K and V beside the ones above.

// None: the joined product of all six gives K and V.
class KeysInQueries {};

// A sliding window layer: K and V, without taps.
class SlidingKeys {
public:
    SlidingKeys(const StoredTensor & k, const StoredTensor & v) : k_(k), v_(v) {}

    PlainKeys project(TargetStep & step, const AttentionInput & input) const;

private:
    StoredTensor k_;
    StoredTensor v_;
};

// A global layer whose K and V are joined with their dynamic convolution taps.
class JoinedTaps {
public:
    JoinedTaps(const StoredTensor & k, const StoredTensor & v) : k_(k), v_(v) {}
    TappedKeys project(TargetStep & step, const AttentionInput & input) const;

private:
    StoredTensor k_;  // wk_dyn
    StoredTensor v_;  // wv_dyn
};

// A global layer with the taps in a second product.
class SeparateTaps {
public:
    SeparateTaps(const StoredTensor & k, const StoredTensor & v, const StoredTensor & k_taps,
                 const StoredTensor & v_taps)
        : k_(k), v_(v), k_taps_(k_taps), v_taps_(v_taps) {}

    const StoredTensor & k() const { return k_; }
    const StoredTensor & v() const { return v_; }
    const StoredTensor & k_taps() const { return k_taps_; }
    const StoredTensor & v_taps() const { return v_taps_; }

private:
    StoredTensor k_;
    StoredTensor v_;
    StoredTensor k_taps_;
    StoredTensor v_taps_;
};

using KeyMatrices = std::variant<KeysInQueries, SlidingKeys, JoinedTaps, SeparateTaps>;

}  // namespace luci::inkling2
