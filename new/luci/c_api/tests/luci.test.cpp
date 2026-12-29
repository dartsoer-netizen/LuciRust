#include <luci/c_api/luci.h>

#include <luci/c_api/tests/prompt.h>
#include <luci/graph/device_kind.h>
#include <luci/testing/check.h>
#include <luci/testing/start.h>

#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <memory>
#include <source_location>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

using luci::testing::Check;

namespace {

using Device = luci::DeviceKind;
using luci::c_api_tests::Prompt;

constexpr int decoded = 6;
// No token id: a refused call leaves it.
constexpr std::int32_t untouched = -1;

struct FreeError {
    void operator()(luci_error * error) const { luci_error_free(error); }
};
struct FreeEngine {
    void operator()(luci_engine * engine) const { luci_engine_free(engine); }
};
struct FreeConversation {
    void operator()(luci_conversation * conversation) const {
        luci_conversation_free(conversation);
    }
};
using ErrorPtr = std::unique_ptr<luci_error, FreeError>;
using EnginePtr = std::unique_ptr<luci_engine, FreeEngine>;
using ConversationPtr = std::unique_ptr<luci_conversation, FreeConversation>;

class CApiTest {
public:
    // The directory holds what luci_synthetic_reference wrote.
    CApiTest(Device device, std::filesystem::path directory)
        : device_(device), directory_(std::move(directory)),
          path_((directory_ / "model.gguf").string()) {}

    void refuses_to_open() {
        luci_engine * engine = nullptr;
        const std::string missing = path_ + ".missing";
        const std::string unreadable = "cannot read the GGUF header of " + missing;
        constexpr std::string_view too_small = "max_ctx and max_chunk must be at least 1";
        const std::int32_t device = LUCI_DEVICE_CPU;
        constexpr std::int32_t unknown_device = 7;
        fails(luci_engine_open(missing.c_str(), Prompt::context, Prompt::chunk, device, &engine),
              unreadable);
        fails(luci_engine_open(nullptr, Prompt::context, Prompt::chunk, device, &engine),
              "model_path is null");
        fails(luci_engine_open(path_.c_str(), Prompt::context, Prompt::chunk, device, nullptr),
              "engine is null");
        fails(luci_engine_open(path_.c_str(), 0, Prompt::chunk, device, &engine), too_small);
        fails(luci_engine_open(path_.c_str(), Prompt::context, -1, device, &engine), too_small);
        fails(luci_engine_open(path_.c_str(), Prompt::context, Prompt::chunk, unknown_device,
                               &engine),
              "unknown device 7");
        Check::that(engine == nullptr);
    }

    // Nothing is computed: every call is refused before.
    void refuses_calls() {
        const EnginePtr engine = open();
        luci_conversation * raw = nullptr;
        fails(luci_conversation_start(nullptr, &raw), "engine is null");
        fails(luci_conversation_start(engine.get(), nullptr), "conversation is null");
        Check::that(raw == nullptr);
        const ConversationPtr conversation = start(*engine);
        // What a refused call leaves in its results.
        constexpr std::int32_t unwritten = -7;
        std::int32_t next = unwritten;
        std::int64_t position = unwritten;
        const std::vector<std::int32_t> ids{1, 2, Prompt::vocabulary};
        constexpr std::string_view no_prefill = "conversation, tokens or next is null";
        constexpr std::string_view no_decode = "conversation or next is null";
        constexpr std::string_view no_position = "conversation or position is null";
        // Prompt::vocabulary is 1024, so it is the first id outside.
        constexpr std::string_view past_vocabulary =
            "token id 1024 is outside the vocabulary of 1024";
        fails(luci_conversation_prefill(nullptr, ids.data(), 2, &next), no_prefill);
        fails(luci_conversation_prefill(conversation.get(), nullptr, 2, &next), no_prefill);
        fails(luci_conversation_prefill(conversation.get(), ids.data(), 2, nullptr), no_prefill);
        fails(luci_conversation_prefill(conversation.get(), ids.data(), 0, &next), "there are no tokens");
        fails(luci_conversation_prefill(conversation.get(), ids.data(), ids.size(), &next), past_vocabulary);
        fails(luci_conversation_prefill(conversation.get(), ids.data(), SIZE_MAX, &next),
              "too many tokens: 18446744073709551615");  // SIZE_MAX
        fails(luci_conversation_decode(conversation.get(), Prompt::vocabulary, &next), past_vocabulary);
        fails(luci_conversation_decode(conversation.get(), -1, &next),
              "token id -1 is outside the vocabulary of 1024");
        fails(luci_conversation_decode(nullptr, 1, &next), no_decode);
        fails(luci_conversation_decode(conversation.get(), 1, nullptr), no_decode);
        fails(luci_conversation_position(nullptr, &position), no_position);
        fails(luci_conversation_position(conversation.get(), nullptr), no_position);
        Check::that(next == unwritten && position == unwritten);
        succeeds(luci_conversation_position(conversation.get(), &position));
        Check::that(position == 0);

        const ConversationPtr second = start(*engine);
        fails(luci_conversation_decode(conversation.get(), 1, &next), "another conversation was started on this engine");

        Check::that(luci_error_message(nullptr) == nullptr);
        luci_error_free(nullptr);
        luci_engine_free(nullptr);
        luci_conversation_free(nullptr);
    }

    // The model has operations that only a GPU computes.
    void refuses_to_compute() {
        const EnginePtr engine = open();
        const ConversationPtr conversation = start(*engine);
        std::int32_t next = untouched;
        const std::vector<std::int32_t> ids{1, 2, 3};
        fails(luci_conversation_prefill(conversation.get(), ids.data(), ids.size(), &next),
              "the CPU cannot compute this graph: it has operations that exist only "
              "as GPU kernels");
        Check::that(next == untouched);
    }

    // Two conversations in turn give what LinearDecoder gives.
    void equals_the_decoder() {
        const std::vector<std::int32_t> expected = reference();
        const EnginePtr engine = open();
        for (int turn = 0; turn < 2; ++turn) {
            const std::vector<std::int32_t> tokens = converse(*engine);
            Check::that(tokens == expected);
        }
    }

private:
    static void succeeds(luci_error * raw, std::source_location where =
                                               std::source_location::current()) {
        const ErrorPtr error(raw);
        if (error) {
            Check::fail(luci_error_message(error.get()), where);
        }
    }

    static void fails(luci_error * raw, std::string_view text,
                      std::source_location where = std::source_location::current()) {
        const ErrorPtr error(raw);
        const std::string_view message = luci_error_message(&Check::value(error.get(), where));
        Check::says(message, text, where);
        std::cout << "error: " << message << '\n';
    }

    EnginePtr open() {
        luci_engine * engine = nullptr;
        succeeds(luci_engine_open(path_.c_str(), Prompt::context, Prompt::chunk,
                                  device_ == Device::gpu ? LUCI_DEVICE_GPU : LUCI_DEVICE_CPU,
                                  &engine));
        return EnginePtr(&Check::value(engine));
    }

    ConversationPtr start(luci_engine & engine) {
        luci_conversation * conversation = nullptr;
        succeeds(luci_conversation_start(&engine, &conversation));
        return ConversationPtr(&Check::value(conversation));
    }

    // A prefill and `decoded` tokens, each fed back.
    std::vector<std::int32_t> converse(luci_engine & engine) {
        const ConversationPtr conversation = start(engine);
        std::vector<std::int32_t> tokens;
        const std::vector<std::int32_t> ids = Prompt::ids();
        std::int32_t next = 0;
        succeeds(luci_conversation_prefill(conversation.get(), ids.data(), ids.size(), &next));
        tokens.push_back(next);
        for (int i = 0; i < decoded; ++i) {
            succeeds(luci_conversation_decode(conversation.get(), tokens.back(), &next));
            tokens.push_back(next);
        }
        std::int64_t position = 0;
        succeeds(luci_conversation_position(conversation.get(), &position));
        Check::that(position == static_cast<std::int64_t>(ids.size()) + decoded);
        return tokens;
    }

    // The tokens of LinearDecoder: the first one and `decoded` more.
    std::vector<std::int32_t> reference() const {
        std::ifstream file(directory_ / "expected.txt");
        if (!file) {
            Check::fail("cannot read expected.txt");
        }
        std::vector<std::int32_t> tokens;
        std::string id;
        while (std::getline(file, id, ',')) {
            tokens.push_back(std::stoi(id));
        }
        constexpr std::size_t reference_tokens = 1 + decoded;
        Check::that(tokens.size() == reference_tokens);
        return tokens;
    }

    Device device_;
    std::filesystem::path directory_;
    std::string path_;
};

}  // namespace

// Arguments: the directory of the files and, for the GPU, "gpu".
int main(int argc, char ** argv) {
    using luci::testing::Start;
    const Start start(argc, argv, luci::testing::Takes::folder, luci::testing::GpuWord::allowed);
    std::vector<luci::testing::Case<CApiTest>> cases{
        {"refuses_to_open", &CApiTest::refuses_to_open},
        {"refuses_calls", &CApiTest::refuses_calls},
    };
    if (start.device() == luci::DeviceKind::gpu) {
        cases.emplace_back("equals_the_decoder", &CApiTest::equals_the_decoder);
    } else {
        cases.emplace_back("refuses_to_compute", &CApiTest::refuses_to_compute);
    }
    return start.run(
        [](const Start & arguments) {
            return CApiTest(arguments.device(), arguments.folder());
        },
        std::move(cases));
}
