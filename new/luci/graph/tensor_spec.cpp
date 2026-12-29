#include <luci/graph/tensor_spec.h>

#include <luci/graph/ggml/context.h>

namespace luci {

std::size_t TensorSpec::bytes() const {
    const ggml::Context context(1, 0);
    return context.tensor(shape_, type_).bytes();
}

}  // namespace luci
