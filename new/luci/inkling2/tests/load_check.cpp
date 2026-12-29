// By hand: makes an Engine of a real file on the GPU, reports time and memory,
// compares the weights that are stored as in the file with it, and destroys it.

#include <luci/inkling2/engine.h>
#include <luci/testing/start.h>

#include <algorithm>
#include <chrono>
#include <format>
#include <fstream>
#include <iostream>
#include <span>
#include <string>

namespace {

constexpr std::size_t chunk = std::size_t{32} * 1024 * 1024;

class LoadCheck {
public:
    explicit LoadCheck(luci::WeightFile & file) : file_(file) {}

    void compare(const luci::StoredTensor & tensor) {
        auto source = file_.tensor(tensor.name());
        if (!source) {
            return;  // derived
        }
        ++compared_;
        for (std::size_t done = 0; done < tensor.bytes(); done += chunk) {
            const std::size_t count = std::min(chunk, tensor.bytes() - done);
            auto expected = file_.read(*source, done, count);
            if (!expected ||
                !std::ranges::equal(std::as_bytes(std::span(*expected)), tensor.read(done, count))) {
                std::cout << "differs: " << tensor.name() << '\n';
                ++different_;
                return;
            }
        }
    }

    int report() const {
        std::cout << "compared " << compared_ << " tensors with the file, " << different_
                  << " differ\n";
        return different_ == 0 && compared_ > 0 ? 0 : 1;
    }

private:
    luci::WeightFile & file_;  // owned by main
    int compared_ = 0;
    int different_ = 0;
};

class DeviceMemory {
public:
    static double gib(std::size_t bytes) {
        // A binary unit is 1024 of the one below: bytes, KiB, MiB, GiB.
        constexpr double unit = 1024.0;
        constexpr double bytes_per_gib = unit * unit * unit;
        return static_cast<double>(bytes) / bytes_per_gib;
    }
    // What a newly opened GPU reports.
    static std::string free() {
        auto backend = luci::Backend::gpu();
        if (!backend) {
            return "unknown";
        }
        return std::to_string(gib(backend->free_memory())) + " GiB";
    }
};

class HostMemory {
public:
    // The peak resident size of this process.
    static std::string peak() {
        std::ifstream status("/proc/self/status");
        std::string line;
        while (std::getline(status, line)) {
            if (line.starts_with("VmHWM:")) {
                return line;
            }
        }
        return "unknown";
    }
};

}  // namespace

// Loads the engine as a server would, reports it and destroys it.
int main(int argc, char ** argv) {
    using luci::testing::Start;
    return Start(argc, argv, luci::testing::Takes::model_file, luci::testing::GpuWord::refused)
        .run([](const Start & arguments) {
        std::cout << "free device memory before: " << DeviceMemory::free() << '\n';
        int result = 1;
        {
            auto backend = luci::Backend::gpu();
            if (!backend) {
                std::cerr << backend.error().message() << '\n';
                return 1;
            }
            using namespace luci::inkling2;
            const CacheSettings settings(512, KvType::q8_0, Fit::to_memory);
            std::cout << "before loading: " << HostMemory::peak() << '\n';
            const auto start = std::chrono::steady_clock::now();
            auto engine = Engine::load(std::move(*backend), arguments.model_file(), settings);
            const std::chrono::duration<double> seconds = std::chrono::steady_clock::now() - start;
            if (!engine) {
                std::cerr << engine.error().message() << '\n';
                return 1;
            }
            const Inkling2Model & model = engine->model();
            std::cout << std::format("loaded {} tensors in {:.1f} s, "
                                     "device memory of the weights {:.3f} GiB\n",
                                     model.tensors().size(), seconds.count(),
                                     DeviceMemory::gib(model.memory()));
            std::cout << std::format("max_ctx {}, {} states, device memory of the KV {:.3f} GiB\n",
                                     engine->kv().size().max_ctx(), engine->kv().states(),
                                     DeviceMemory::gib(engine->kv().memory()));
            std::cout << "free device memory loaded: " << DeviceMemory::free() << '\n';
            std::cout << "after loading: " << HostMemory::peak() << '\n';
            auto file = luci::WeightFile::open(arguments.model_file());
            if (!file) {
                return 1;
            }
            LoadCheck check(*file);
            for (const luci::StoredTensor & tensor : model.tensors()) {
                check.compare(tensor);
            }
            result = check.report();
        }
        std::cout << "free device memory after: " << DeviceMemory::free() << '\n';
        return result;
    });
}
