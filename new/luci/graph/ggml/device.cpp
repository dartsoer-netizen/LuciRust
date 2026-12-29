#include <luci/graph/ggml/device.h>

#include <ggml-alloc.h>
#include <ggml-backend.h>
#include <ggml-cpu.h>

namespace luci::ggml {

std::optional<Device> Device::cpu() {
    return opened(ggml_backend_cpu_init());
}

bool Device::has_gpu() {
    return ggml_backend_dev_by_type(GGML_BACKEND_DEVICE_TYPE_GPU) != nullptr;
}

std::optional<Device> Device::gpu() {
    ggml_backend_dev_t device = ggml_backend_dev_by_type(GGML_BACKEND_DEVICE_TYPE_GPU);
    return device == nullptr ? std::nullopt : opened(ggml_backend_dev_init(device, nullptr));
}

std::optional<Device> Device::opened(ggml_backend * backend) {
    if (backend == nullptr) {
        return std::nullopt;
    }
    return Device(backend);
}

std::optional<Allocator> Device::allocator() const {
    ggml_gallocr_t allocator =
        ggml_gallocr_new(ggml_backend_get_default_buffer_type(backend_.get()));
    if (allocator == nullptr) {
        return std::nullopt;
    }
    return Allocator(allocator);
}

void Device::Deleter::operator()(ggml_backend * backend) const {
    ggml_backend_free(backend);
}

}  // namespace luci::ggml
