#include <luci/graph/ggml/quantizer.h>
#include <luci/testing/check.h>
#include <luci/testing/start.h>

#include <vector>

using luci::testing::Check;

namespace {

class QuantizerTest {
public:
    void quantizes_whole_rows() {
        const auto blocks = Check::value(luci::ggml::Quantizer::q8_0(values_, 32));
        Check::that(!blocks.empty());
    }

    void refuses_a_row_length_that_is_no_multiple_of_32() {
        for (const std::int64_t row : {0, -32, 16}) {
            const auto blocks = luci::ggml::Quantizer::q8_0(values_, row);
            Check::fails(blocks, "the row length of q8_0 is not a multiple of 32");
        }
    }

    void refuses_part_of_a_row() {
        const auto blocks = luci::ggml::Quantizer::q8_0(values_, 64);
        Check::fails(blocks, "the values of q8_0 are not whole rows");
    }

private:
    std::vector<float> values_ = std::vector<float>(96, 1.0f);
};

}  // namespace

int main(int argc, char ** argv) {
    using luci::testing::Start;
    const Start start(argc, argv, luci::testing::Takes::nothing, luci::testing::GpuWord::refused);
    return start.run(
        [](const Start &) { return QuantizerTest(); },
        {
            {"quantizes_whole_rows", &QuantizerTest::quantizes_whole_rows},
            {"refuses_part_of_a_row", &QuantizerTest::refuses_part_of_a_row},
            {"refuses_a_row_length_that_is_no_multiple_of_32", &QuantizerTest::refuses_a_row_length_that_is_no_multiple_of_32},
        });
}
