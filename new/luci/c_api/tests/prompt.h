#pragma once

#include <cstddef>
#include <cstdint>
#include <vector>

namespace luci::c_api_tests {

// The prompt of the tests of the C interface and the settings it is run with:
// the id at position i is (i * id_stride + i * i % id_period) % vocabulary.
class Prompt {
public:
    static constexpr std::int32_t context = 2048;
    static constexpr std::int32_t chunk = 512;
    // The vocabulary of the synthetic model.
    static constexpr std::int32_t vocabulary = 1024;
    // Two chunks and a remainder.
    static constexpr std::size_t prompt_tokens = 1100;

    static std::vector<std::int32_t> ids() {
        std::vector<std::int32_t> ids;
        ids.reserve(prompt_tokens);
        for (std::size_t i = 0; i < prompt_tokens; ++i) {
            const auto step = static_cast<std::int32_t>(i);
            ids.push_back((step * id_stride + step * step % id_period) % vocabulary);
        }
        return ids;
    }

private:
    static constexpr std::int32_t id_stride = 39;
    static constexpr std::int32_t id_period = 11;
};

}  // namespace luci::c_api_tests
