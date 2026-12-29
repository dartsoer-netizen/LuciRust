#include <luci/graph/tensor_set.h>

#include <stdexcept>
#include <string>

namespace luci {

std::optional<StoredTensor> TensorSet::find(std::string_view name) const {
    for (const StoredTensor & tensor : tensors_) {
        if (tensor.name() == name) {
            return tensor;
        }
    }
    return std::nullopt;
}

StoredTensor TensorSet::at(std::string_view name) const {
    const std::optional<StoredTensor> found = find(name);
    if (!found) {
        throw std::out_of_range("the tensor set has no " + std::string(name));
    }
    return *found;
}

}  // namespace luci
