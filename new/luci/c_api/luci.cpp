// The C interface: it translates between luci.h and the engine, and nothing
// else. Every function that can fail runs inside guarded(), so no exception
// leaves the library.
#include <luci/c_api/luci.h>

#include <luci/graph/backend.h>
#include <luci/graph/result.h>
#include <luci/inkling2/cache_settings.h>
#include <luci/inkling2/engine.h>
#include <luci/inkling2/linear_decoder.h>

#include <cstddef>
#include <cstdint>
#include <exception>
#include <limits>
#include <memory>
#include <span>
#include <string>
#include <utility>

struct luci_error {
    std::string message;
};

struct luci_engine {
    luci::inkling2::Engine engine;
};

struct luci_conversation {
    luci::inkling2::LinearDecoder decoder;  // borrows the engine of its luci_engine
};

namespace {

using luci::Error;
using luci::Result;

// What is returned when there is no memory for an error. It is never freed. The
// message is short enough to need no memory of its own.
luci_error * no_memory() noexcept {
    static luci_error error{"out of memory"};
    return &error;
}

luci_error * failed(const char * message) noexcept {
    try {
        return std::make_unique<luci_error>(luci_error{message}).release();
    } catch (...) {
        return no_memory();
    }
}

// Runs `body`, which returns a Result<void>, and makes an error of its failure.
template <class Body>
luci_error * guarded(Body body) noexcept {
    try {
        const Result<void> done = body();
        return done ? nullptr : failed(done.error().message().c_str());
    } catch (const std::exception & exception) {
        return failed(exception.what());
    } catch (...) {
        return failed("unknown error");
    }
}

Result<luci::Backend> backend_of(std::int32_t device) {
    switch (device) {
        case LUCI_DEVICE_CPU: return luci::Backend::cpu();
        case LUCI_DEVICE_GPU: return luci::Backend::gpu();
        default: return Error("unknown device " + std::to_string(device));
    }
}

}  // namespace

extern "C" {

const char * luci_error_message(const luci_error * error) {
    return error == nullptr ? nullptr : error->message.c_str();
}

void luci_error_free(luci_error * error) {
    if (error != no_memory()) {
        const std::unique_ptr<luci_error> owned(error);
    }
}

luci_error * luci_engine_open(const char * model_path, std::int32_t max_ctx,
                              std::int32_t max_chunk, std::int32_t device,
                              luci_engine ** engine) {
    return guarded([&]() -> Result<void> {
        if (engine == nullptr) {
            return Error("engine is null");
        }
        *engine = nullptr;
        if (model_path == nullptr) {
            return Error("model_path is null");
        }
        if (max_ctx < 1 || max_chunk < 1) {
            return Error("max_ctx and max_chunk must be at least 1");
        }
        Result<luci::Backend> backend = backend_of(device);
        if (!backend) {
            return backend.error();
        }
        using namespace luci::inkling2;
        const CacheSettings settings(max_chunk, KvType::q8_0, Fit::off, max_ctx);
        Result<Engine> loaded = Engine::load(std::move(*backend), model_path, settings);
        if (!loaded) {
            return std::move(loaded).error();
        }
        *engine = std::make_unique<luci_engine>(luci_engine{std::move(*loaded)}).release();
        return {};
    });
}

void luci_engine_free(luci_engine * engine) { const std::unique_ptr<luci_engine> owned(engine); }

luci_error * luci_conversation_start(luci_engine * engine, luci_conversation ** conversation) {
    return guarded([&]() -> Result<void> {
        if (conversation == nullptr) {
            return Error("conversation is null");
        }
        *conversation = nullptr;
        if (engine == nullptr) {
            return Error("engine is null");
        }
        *conversation = std::make_unique<luci_conversation>(
                            luci_conversation{luci::inkling2::LinearDecoder::start(engine->engine)})
                            .release();
        return {};
    });
}

luci_error * luci_conversation_prefill(luci_conversation * conversation,
                                       const std::int32_t * tokens, std::size_t count,
                                       std::int32_t * next) {
    return guarded([&]() -> Result<void> {
        if (conversation == nullptr || tokens == nullptr || next == nullptr) {
            return Error("conversation, tokens or next is null");
        }
        // No context is this long, and positions are counted in signed numbers.
        if (count > static_cast<std::size_t>(std::numeric_limits<std::int32_t>::max())) {
            return Error("too many tokens: " + std::to_string(count));
        }
        const Result<std::int32_t> greedy = conversation->decoder.prefill({tokens, count});
        if (!greedy) {
            return greedy.error();
        }
        *next = *greedy;
        return {};
    });
}

luci_error * luci_conversation_decode(luci_conversation * conversation, std::int32_t token,
                                      std::int32_t * next) {
    return guarded([&]() -> Result<void> {
        if (conversation == nullptr || next == nullptr) {
            return Error("conversation or next is null");
        }
        const Result<std::int32_t> greedy = conversation->decoder.decode(token);
        if (!greedy) {
            return greedy.error();
        }
        *next = *greedy;
        return {};
    });
}

luci_error * luci_conversation_position(const luci_conversation * conversation,
                                        std::int64_t * position) {
    return guarded([&]() -> Result<void> {
        if (conversation == nullptr || position == nullptr) {
            return Error("conversation or position is null");
        }
        *position = conversation->decoder.position();
        return {};
    });
}

void luci_conversation_free(luci_conversation * conversation) {
    const std::unique_ptr<luci_conversation> owned(conversation);
}

}  // extern "C"
