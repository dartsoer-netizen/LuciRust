#pragma once

#include <luci/graph/tensor.h>

namespace luci::inkling2::ops {

// What a kernel reads once for K and once for V.
class KvPair {
public:
    KvPair(const Tensor & k, const Tensor & v) : k_(k), v_(v) {}
    const Tensor & k() const { return k_; }
    const Tensor & v() const { return v_; }

private:
    Tensor k_;
    Tensor v_;
};

}  // namespace luci::inkling2::ops
