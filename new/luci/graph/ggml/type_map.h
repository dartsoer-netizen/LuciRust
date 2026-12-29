#pragma once

// Internal to the wrappers: the one mapping of ElementType to ggml's types.

#include <luci/graph/require.h>
#include <luci/graph/element_type.h>

#include <ggml.h>

#include <array>
#include <optional>
#include <utility>

namespace luci::ggml {

class TypeMap {
public:
    static ggml_type of(ElementType type) {
        for (const auto & [element, ggml] : table) {
            if (element == type) {
                return ggml;
            }
        }
        Require::fail();
    }

    // None for a type that has no ElementType.
    static std::optional<ElementType> element(ggml_type type) {
        for (const auto & [element, ggml] : table) {
            if (ggml == type) {
                return element;
            }
        }
        return std::nullopt;
    }

private:
    static constexpr std::array<std::pair<ElementType, ggml_type>, 18> table{{
        {ElementType::f32, GGML_TYPE_F32},
        {ElementType::f16, GGML_TYPE_F16},
        {ElementType::bf16, GGML_TYPE_BF16},
        {ElementType::i32, GGML_TYPE_I32},
        {ElementType::q2_0, GGML_TYPE_Q2_0},
        {ElementType::q4_0, GGML_TYPE_Q4_0},
        {ElementType::q8_0, GGML_TYPE_Q8_0},
        {ElementType::q4_k, GGML_TYPE_Q4_K},
        {ElementType::q5_k, GGML_TYPE_Q5_K},
        {ElementType::q6_k, GGML_TYPE_Q6_K},
        {ElementType::iq1_s, GGML_TYPE_IQ1_S},
        {ElementType::iq2_xxs, GGML_TYPE_IQ2_XXS},
        {ElementType::iq2_xs, GGML_TYPE_IQ2_XS},
        {ElementType::iq2_s, GGML_TYPE_IQ2_S},
        {ElementType::iq3_xxs, GGML_TYPE_IQ3_XXS},
        {ElementType::iq3_s, GGML_TYPE_IQ3_S},
        {ElementType::iq4_nl, GGML_TYPE_IQ4_NL},
        {ElementType::iq4_xs, GGML_TYPE_IQ4_XS},
    }};
};

}  // namespace luci::ggml
