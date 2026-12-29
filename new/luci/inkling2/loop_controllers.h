#pragma once

#include <luci/inkling2/target_step.h>
#include <luci/graph/stored_tensor.h>

#include <variant>

namespace luci::inkling2 {

// The low-rank loop controller weights of one part of a core layer.
class LoopControllers {
public:
    LoopControllers(const StoredTensor & down, const StoredTensor & gate_forget)
        : down_(down), gate_forget_(gate_forget) {}

    // Whether the fused kernels for one token take these weights.
    bool fused() const {
        return down_.type_name() == "q8_0" && gate_forget_.type_name() == "q8_0" &&
               gate_forget_.shape().sizes()[0] == 64;
    }
    // Blends `message` into `x` and applies the RMS norm with `norm`. The result
    // is three dimensional.
    Tensor steer(TargetStep & step, const Tensor & x, const Tensor & message,
                 const StoredTensor & norm) const;

private:
    StoredTensor down_;
    StoredTensor gate_forget_;
};

// Only core layers have controllers.
using CoreControllers = std::variant<std::monostate, LoopControllers>;

}  // namespace luci::inkling2
