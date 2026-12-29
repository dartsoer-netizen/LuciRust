#pragma once

namespace luci {

// What computes on a device. The GPU kernels take fewer shapes than the CPU,
// which has none for the models' own operations.
enum class DeviceKind { cpu, gpu };

}  // namespace luci
