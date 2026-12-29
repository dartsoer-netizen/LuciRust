#include <luci/graph/ggml/device.h>

#include <ggml-alloc.h>
#include <ggml-backend.h>
#include <ggml-cpu.h>

namespace luci::ggml {

Result<Device> Device::cpu() {
    return opened(ggml_backend_cpu_init());
}

Result<Device> Device::gpu() {
    ggml_backend_dev_t device = ggml_backend_dev_by_type(GGML_BACKEND_DEVICE_TYPE_GPU);
    if (device == nullptr) {
        return Error("there is no GPU, or this build has no GPU backend");
    }
    return opened(ggml_backend_dev_init(device, nullptr));
}

Result<Device> Device::opened(ggml_backend * backend) {
    Handle handle(backend);
    if (!handle) {
        return Error("cannot open the backend");
    }
    return Device(std::move(handle));
}

DeviceKind Device::kind() const {
    const auto type = ggml_backend_dev_type(ggml_backend_get_device(backend_.get()));
    return type == GGML_BACKEND_DEVICE_TYPE_CPU ? DeviceKind::cpu : DeviceKind::gpu;
}

std::size_t Device::free_memory() const {
    std::size_t free = 0;
    std::size_t total = 0;
    ggml_backend_dev_memory(ggml_backend_get_device(backend_.get()), &free, &total);
    return free;
}

Result<Allocator> Device::allocate(ComputeGraph & graph) const {
    return Allocator::make(ggml_backend_get_default_buffer_type(backend_.get()), graph);
}

void Device::Deleter::operator()(ggml_backend * backend) const {
    ggml_backend_free(backend);
}

}  // namespace luci::ggml
