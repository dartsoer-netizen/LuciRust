// By hand: loads a real file on the GPU, reports time and memory, and compares
// the weights that are stored as in the file with it.

#include <luci/inkling2/model.h>

#include <algorithm>
#include <chrono>
#include <cstdio>
#include <fstream>
#include <string>

namespace {

constexpr std::size_t chunk = 32 * 1024 * 1024;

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
            if (!expected || *expected != tensor.read(done, count)) {
                std::printf("differs: %s\n", std::string(tensor.name()).c_str());
                ++different_;
                return;
            }
        }
    }

    int report() const {
        std::printf("compared %d tensors with the file, %d differ\n", compared_, different_);
        return different_ == 0 && compared_ > 0 ? 0 : 1;
    }

private:
    luci::WeightFile & file_;  // owned by main
    int compared_ = 0;
    int different_ = 0;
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

int main(int argc, char ** argv) {
    if (argc != 2) {
        std::fprintf(stderr, "usage: luci_load_check model.gguf\n");
        return 1;
    }
    auto backend = luci::Backend::gpu();
    if (!backend) {
        std::fprintf(stderr, "%s\n", backend.error().message().c_str());
        return 1;
    }
    std::printf("before loading: %s\n", HostMemory::peak().c_str());
    const auto start = std::chrono::steady_clock::now();
    auto model = luci::inkling2::Inkling2Model::load(*backend, argv[1]);
    const std::chrono::duration<double> seconds = std::chrono::steady_clock::now() - start;
    if (!model) {
        std::fprintf(stderr, "%s\n", model.error().message().c_str());
        return 1;
    }
    std::printf("loaded %zu tensors in %.1f s, device memory %.3f GiB\n",
                model->tensors().size(), seconds.count(),
                static_cast<double>(model->memory()) / (1024.0 * 1024.0 * 1024.0));
    std::printf("after loading: %s\n", HostMemory::peak().c_str());
    auto file = luci::WeightFile::open(argv[1]);
    if (!file) {
        return 1;
    }
    LoadCheck check(*file);
    for (const luci::StoredTensor & tensor : model->tensors()) {
        check.compare(tensor);
    }
    return check.report();
}
