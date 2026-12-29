#pragma once

// Internal to the wrappers: the one mapping of ElementType to ggml's types.

#include <luci/graph/element_type.h>

#include <ggml.h>

namespace luci::ggml {

class TypeMap {
public:
    static ggml_type of(ElementType type) {
        switch (type) {
            case ElementType::f32: return GGML_TYPE_F32;
            case ElementType::f16: return GGML_TYPE_F16;
            case ElementType::i32: return GGML_TYPE_I32;
            case ElementType::q8_0: return GGML_TYPE_Q8_0;
            case ElementType::iq4_nl: return GGML_TYPE_IQ4_NL;
        }
        GGML_ABORT("unknown element type");
    }
};

}  // namespace luci::ggml
