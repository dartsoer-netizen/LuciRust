#include <luci/graph/tensor_set.h>

namespace luci {

std::optional<StoredTensor> TensorSet::find(std::string_view name) const {
    for (const StoredTensor & tensor : tensors_) {
        if (tensor.name() == name) {
            return tensor;
        }
    }
    return std::nullopt;
}

}  // namespace luci
