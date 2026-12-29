#pragma once

namespace luci {

// The type of the elements of a tensor. The names are ggml's.
enum class ElementType { f32, f16, i32, q8_0, iq4_nl };

}  // namespace luci
