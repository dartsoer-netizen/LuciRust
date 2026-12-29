#pragma once

#include <luci/graph/stored_tensor.h>

#include <variant>

namespace luci::inkling2 {

// The low-rank loop controller weights of one part of a core layer.
class LoopControllers {
public:
    LoopControllers(const StoredTensor & down, const StoredTensor & gate_forget)
        : down_(down), gate_forget_(gate_forget) {}

    const StoredTensor & down() const { return down_; }
    const StoredTensor & gate_forget() const { return gate_forget_; }

private:
    StoredTensor down_;
    StoredTensor gate_forget_;
};

// Only core layers have controllers.
using CoreControllers = std::variant<std::monostate, LoopControllers>;

}  // namespace luci::inkling2
