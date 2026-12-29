#include <luci/c_api/luci.h>

#include <luci/graph/backend.h>
#include <luci/inkling2/engine.h>
#include <luci/inkling2/linear_decoder.h>
#include <luci/testing/check.h>
#include <luci/testing/start.h>
#include <tests/inkling2_synthetic/model.h>

#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <iostream>
#include <memory>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

namespace {

using Device = luci::DeviceKind;

// The vocabulary of the synthetic model.
constexpr std::int32_t vocabulary = 1024;
constexpr std::int32_t context = 2048;
constexpr std::int32_t chunk = 512;
// Two chunks and a remainder.
constexpr std::size_t prompt_tokens = 1100;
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
    CApiTest(Device device, const std::filesystem::path & directory)
        : device_(device),
          // The CPU and the GPU test run at the same time, each writes its own file.
          path_((directory / (device == Device::gpu ? "c_api_gpu.gguf" : "c_api.gguf"))
                    .string()) {
        luci::fixtures::Model model(luci::fixtures::Variant::fused,
                                    luci::fixtures::FileData::finite,
                                    luci::fixtures::Defect::none,
                                    luci::fixtures::Heads::computable);
        check_.that(static_cast<bool>(model.write(path_)));
    }

    void refuses_to_open() {
        luci_engine * engine = nullptr;
        const std::string missing = path_ + ".missing";
        const std::int32_t device = LUCI_DEVICE_CPU;
        fails(luci_engine_open(missing.c_str(), context, chunk, device, &engine), "missing");
        fails(luci_engine_open(nullptr, context, chunk, device, &engine), "model_path is null");
        fails(luci_engine_open(path_.c_str(), context, chunk, device, nullptr), "engine is null");
        fails(luci_engine_open(path_.c_str(), 0, chunk, device, &engine), "at least 1");
        fails(luci_engine_open(path_.c_str(), context, -1, device, &engine), "at least 1");
        fails(luci_engine_open(path_.c_str(), context, chunk, 7, &engine), "unknown device 7");
        check_.that(engine == nullptr);
    }

    // Nothing is computed: every call is refused before.
    void refuses_calls() {
        const EnginePtr engine = open();
        if (!engine) {
            return;
        }
        luci_conversation * raw = nullptr;
        fails(luci_conversation_start(nullptr, &raw), "engine is null");
        fails(luci_conversation_start(engine.get(), nullptr), "conversation is null");
        check_.that(raw == nullptr);
        const ConversationPtr conversation = start(*engine);
        if (!conversation) {
            return;
        }
        std::int32_t next = -7;
        std::int64_t position = -7;
        const std::vector<std::int32_t> ids{1, 2, vocabulary};
        fails(luci_conversation_prefill(nullptr, ids.data(), 2, &next), "null");
        fails(luci_conversation_prefill(conversation.get(), nullptr, 2, &next), "null");
        fails(luci_conversation_prefill(conversation.get(), ids.data(), 2, nullptr), "null");
        fails(luci_conversation_prefill(conversation.get(), ids.data(), 0, &next), "");
        fails(luci_conversation_prefill(conversation.get(), ids.data(), ids.size(), &next), "");
        fails(luci_conversation_prefill(conversation.get(), ids.data(), SIZE_MAX, &next),
              "too many tokens");
        fails(luci_conversation_decode(conversation.get(), vocabulary, &next), "");
        fails(luci_conversation_decode(conversation.get(), -1, &next), "");
        fails(luci_conversation_decode(nullptr, 1, &next), "null");
        fails(luci_conversation_decode(conversation.get(), 1, nullptr), "null");
        fails(luci_conversation_position(nullptr, &position), "null");
        fails(luci_conversation_position(conversation.get(), nullptr), "null");
        check_.that(next == -7 && position == -7);
        succeeds(luci_conversation_position(conversation.get(), &position));
        check_.that(position == 0);

        const ConversationPtr second = start(*engine);
        fails(luci_conversation_decode(conversation.get(), 1, &next), "another conversation");

        check_.that(luci_error_message(nullptr) == nullptr);
        luci_error_free(nullptr);
        luci_engine_free(nullptr);
        luci_conversation_free(nullptr);
    }

    // The model has operations that only a GPU computes.
    void refuses_to_compute() {
        const EnginePtr engine = open();
        if (!engine) {
            return;
        }
        const ConversationPtr conversation = start(*engine);
        if (!conversation) {
            return;
        }
        std::int32_t next = untouched;
        const std::vector<std::int32_t> ids{1, 2, 3};
        fails(luci_conversation_prefill(conversation.get(), ids.data(), ids.size(), &next),
              "only as GPU kernels");
        check_.that(next == untouched);
    }

    // Two conversations in turn give what LinearDecoder gives.
    void equals_the_decoder() {
        const std::vector<std::int32_t> expected = reference();
        const EnginePtr engine = open();
        if (!engine) {
            return;
        }
        for (int turn = 0; turn < 2; ++turn) {
            const std::vector<std::int32_t> tokens = converse(*engine);
            check_.that(!expected.empty() && tokens == expected);
        }
    }

    int exit_code() const { return check_.exit_code(); }

private:
    static std::vector<std::int32_t> prompt() {
        std::vector<std::int32_t> ids;
        ids.reserve(prompt_tokens);
        for (std::size_t i = 0; i < prompt_tokens; ++i) {
            const auto step = static_cast<std::int32_t>(i);
            ids.push_back((step * 39 + step * step % 11) % vocabulary);
        }
        return ids;
    }

    void succeeds(luci_error * raw) {
        const ErrorPtr error(raw);
        check_.that(!error);
        if (error) {
            std::cerr << luci_error_message(error.get()) << '\n';
        }
    }

    void fails(luci_error * raw, std::string_view text) {
        const ErrorPtr error(raw);
        check_.that(static_cast<bool>(error));
        if (!error) {
            return;
        }
        const std::string_view message = luci_error_message(error.get());
        check_.that(!message.empty() && message.find(text) != std::string_view::npos);
        std::cout << "error: " << message << '\n';
    }

    EnginePtr open() {
        luci_engine * engine = nullptr;
        succeeds(luci_engine_open(path_.c_str(), context, chunk,
                                  device_ == Device::gpu ? LUCI_DEVICE_GPU : LUCI_DEVICE_CPU,
                                  &engine));
        return EnginePtr(engine);
    }

    ConversationPtr start(luci_engine & engine) {
        luci_conversation * conversation = nullptr;
        succeeds(luci_conversation_start(&engine, &conversation));
        return ConversationPtr(conversation);
    }

    // A prefill and `decoded` tokens, each fed back.
    std::vector<std::int32_t> converse(luci_engine & engine) {
        const ConversationPtr conversation = start(engine);
        std::vector<std::int32_t> tokens;
        if (!conversation) {
            return tokens;
        }
        const std::vector<std::int32_t> ids = prompt();
        std::int32_t next = 0;
        succeeds(luci_conversation_prefill(conversation.get(), ids.data(), ids.size(), &next));
        tokens.push_back(next);
        for (int i = 0; i < decoded; ++i) {
            succeeds(luci_conversation_decode(conversation.get(), tokens.back(), &next));
            tokens.push_back(next);
        }
        std::int64_t position = 0;
        succeeds(luci_conversation_position(conversation.get(), &position));
        check_.that(position == static_cast<std::int64_t>(ids.size()) + decoded);
        return tokens;
    }

    std::vector<std::int32_t> reference() {
        using namespace luci::inkling2;
        std::vector<std::int32_t> tokens;
        luci::Result<luci::Backend> backend = luci::Backend::gpu();
        check_.that(static_cast<bool>(backend));
        if (!backend) {
            return tokens;
        }
        const CacheSettings settings(chunk, KvType::q8_0, Fit::off, context);
        luci::Result<Engine> engine = Engine::load(std::move(*backend), path_, settings);
        check_.that(static_cast<bool>(engine));
        if (!engine) {
            return tokens;
        }
        LinearDecoder decoder = LinearDecoder::start(*engine);
        const std::vector<std::int32_t> ids = prompt();
        luci::Result<std::int32_t> next = decoder.prefill(ids);
        for (int i = 0; next && i < decoded; ++i) {
            tokens.push_back(*next);
            next = decoder.decode(*next);
        }
        check_.that(static_cast<bool>(next));
        if (next) {
            tokens.push_back(*next);
        }
        return tokens;
    }

    Device device_;
    std::string path_;
    luci::testing::Check check_;
};

}  // namespace

// Arguments: a directory for the model and, for the GPU, "gpu".
int main(int argc, char ** argv) {
    using luci::testing::Start;
    return Start(argc, argv, luci::testing::Takes::folder, luci::testing::GpuWord::allowed)
        .run([](const Start & arguments) {
        const bool gpu = arguments.device() == luci::DeviceKind::gpu;
        if (gpu && !luci::Backend::gpu()) {
            return 77;
        }
        CApiTest test(gpu ? Device::gpu : Device::cpu, arguments.folder());
        test.refuses_to_open();
        test.refuses_calls();
        if (gpu) {
            test.equals_the_decoder();
        } else {
            test.refuses_to_compute();
        }
        return test.exit_code();
    });
}
