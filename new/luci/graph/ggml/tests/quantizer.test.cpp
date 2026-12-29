#include <luci/graph/ggml/quantizer.h>
#include <luci/testing/check.h>
#include <luci/testing/start.h>

#include <vector>

namespace {

class QuantizerTest {
public:
    void quantizes_whole_rows() {
        const auto blocks = luci::ggml::Quantizer::q8_0(values_, 32);
        check_.that(blocks && !blocks->empty());
    }

    void refuses_a_row_length_that_is_no_multiple_of_32() {
        for (const std::int64_t row : {0, -32, 16}) {
            const auto blocks = luci::ggml::Quantizer::q8_0(values_, row);
            check_.that(!blocks && blocks.error().message() ==
                                       "the row length of q8_0 is not a multiple of 32");
        }
    }

    void refuses_part_of_a_row() {
        const auto blocks = luci::ggml::Quantizer::q8_0(values_, 64);
        check_.that(!blocks && blocks.error().message() ==
                                   "the values of q8_0 are not whole rows");
    }

    int exit_code() const { return check_.exit_code(); }

private:
    std::vector<float> values_ = std::vector<float>(96, 1.0f);
    luci::testing::Check check_;
};

}  // namespace

int main(int argc, char ** argv) {
    using luci::testing::Start;
    return Start(argc, argv, luci::testing::Takes::nothing, luci::testing::GpuWord::refused)
        .run([](const Start &) {
        QuantizerTest test;
        test.quantizes_whole_rows();
        test.refuses_part_of_a_row();
        test.refuses_a_row_length_that_is_no_multiple_of_32();
        return test.exit_code();
    });
}
