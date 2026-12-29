#pragma once

#include <luci/graph/device_kind.h>

#include <cstddef>
#include <cstdio>
#include <exception>
#include <span>
#include <string>
#include <string_view>

namespace luci::testing {

// What the command line of a test program names before the optional "gpu".
enum class Takes { nothing, folder, folder_and_fixtures, model_file };

// Whether the program runs on the GPU when "gpu" follows.
enum class GpuWord { refused, allowed };

// The start of one test program: its command line, and the end of an exception
// that leaves the test.
class Start {
public:
    // Borrows argv, which lives as long as main.
    Start(int argc, const char * const * argv, Takes takes, GpuWord gpu) noexcept
        : arguments_(argv, static_cast<std::size_t>(argc)), takes_(takes), gpu_(gpu) {}

    // The exit code of body(*this). 2 if an argument is missing or not
    // understood, 1 if an exception leaves body.
    template <class Body>
    int run(Body body) const noexcept {
        try {
            if (arguments_.size() <= required()) {
                std::fputs(usage(), stderr);
                return 2;
            }
            const auto rest = arguments_.subspan(required() + 1);
            if (!rest.empty()) {
                const bool known =
                    gpu_ == GpuWord::allowed && std::string_view(rest.front()) == "gpu";
                if (!known || rest.size() > 1) {
                    std::fputs("unexpected argument: ", stderr);
                    std::fputs(known ? rest.subspan(1).front() : rest.front(), stderr);
                    std::fputs("\n", stderr);
                    return 2;
                }
            }
            return body(*this);
        } catch (const std::exception & thrown) {
            std::fputs(thrown.what(), stderr);
            std::fputs("\n", stderr);
        } catch (...) {
            std::fputs("unknown exception\n", stderr);
        }
        return 1;
    }

    // Empty unless the program takes the argument.
    std::string folder() const { return argument(1); }
    std::string fixtures() const { return argument(2); }
    std::string model_file() const { return argument(1); }

    DeviceKind device() const {
        // run() lets nothing but "gpu" follow the required arguments.
        return arguments_.size() > required() + 1 ? DeviceKind::gpu : DeviceKind::cpu;
    }

private:
    std::size_t required() const noexcept {
        switch (takes_) {
        case Takes::nothing: return 0;
        case Takes::folder:
        case Takes::model_file: return 1;
        case Takes::folder_and_fixtures: return 2;
        }
        return 0;
    }
    const char * usage() const noexcept {
        switch (takes_) {
        case Takes::nothing: break;
        case Takes::folder: return "missing argument: folder\n";
        case Takes::folder_and_fixtures: return "missing arguments: folder fixtures\n";
        case Takes::model_file: return "missing argument: model.gguf\n";
        }
        return "missing argument: program name\n";
    }
    std::string argument(std::size_t at) const {
        return at < arguments_.size() ? std::string(arguments_.subspan(at).front()) : std::string();
    }

    std::span<const char * const> arguments_;
    Takes takes_;
    GpuWord gpu_;
};

}  // namespace luci::testing
