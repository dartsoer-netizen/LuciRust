#pragma once

namespace luci {

// What computes on a device. The GPU kernels take fewer shapes than the CPU,
// which has none for the models' own operations.
enum class DeviceKind { cpu, gpu };

// Where the operations of a graph have kernels, said when the Graph is made:
// those of Tensor::custom have them only on a GPU.
enum class KernelsOn { every_device, gpu_only };

}  // namespace luci
