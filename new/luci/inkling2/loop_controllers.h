#pragma once

#include <luci/inkling2/target_step.h>
#include <luci/graph/stored_tensor.h>

#include <variant>

namespace luci::inkling2 {

// Whether the fused kernel of a controller matrix takes its weights.
enum class ControllerMatrix { fusable, separate_only };

// The low-rank loop controller weights of one part of a core layer.
class LoopControllers {
public:
    LoopControllers(const StoredTensor & down, const StoredTensor & gate_forget)
        : down_(down),
          gate_forget_(gate_forget),
          down_matrix_(fusable_down(down)),
          gate_matrix_(fusable_gate(gate_forget)) {}

    // Blends `message` into `x` and applies the RMS norm with `norm`, for
    // several streams at once: [H, T, N].
    Tensor steer(TargetStep & step, const Tensor & x, const Tensor & message,
                 const StoredTensor & norm) const;
    // The same for one stream, [H, T].
    Tensor steer_rows(TargetStep & step, const Tensor & x, const Tensor & message,
                      const StoredTensor & norm) const;

private:
    // The rank that the fused blend takes.
    static constexpr std::int64_t fused_rank = 64;

    // The fused kernels take q8_0 matrices: the down one if a row of H fills
    // whole blocks, the gate and forget one of rank 64.
    static ControllerMatrix fusable_down(const StoredTensor & down) {
        // Its rows hold 2H values.
        const std::int64_t block = ElementBlock::values(ElementType::q8_0);
        return down.holds(ElementType::q8_0) && down.shape().size(Axis::x) % (2 * block) == 0
                   ? ControllerMatrix::fusable
                   : ControllerMatrix::separate_only;
    }
    static ControllerMatrix fusable_gate(const StoredTensor & gate_forget) {
        return gate_forget.holds(ElementType::q8_0) &&
                       gate_forget.shape().size(Axis::x) == fused_rank
                   ? ControllerMatrix::fusable
                   : ControllerMatrix::separate_only;
    }
    ControllerKernels blend_kernels(const TargetStep & step) const {
        return gate_matrix_ == ControllerMatrix::fusable ? step.kernels().controllers()
                                                         : ControllerKernels::separate;
    }
    Tensor gate(TargetStep & step, const Tensor & x, const Tensor & message) const;

    StoredTensor down_;
    StoredTensor gate_forget_;
    ControllerMatrix down_matrix_;
    ControllerMatrix gate_matrix_;
};

// Only core layers have controllers.
using CoreControllers = std::variant<std::monostate, LoopControllers>;

}  // namespace luci::inkling2
