#pragma once

namespace luci {

// The type of the elements of a tensor. The names are ggml's.
enum class ElementType {
    f32,
    f16,
    bf16,
    i32,
    q2_0,
    q4_0,
    q8_0,
    q4_k,
    q5_k,
    q6_k,
    iq1_s,
    iq2_xxs,
    iq2_xs,
    iq2_s,
    iq3_xxs,
    iq3_s,
    iq4_nl,
    iq4_xs,
};

}  // namespace luci
