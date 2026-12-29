#include <luci/graph/element_type.h>
#include <luci/graph/ggml/type_map.h>

#include <ggml.h>

namespace luci {

std::int64_t ElementBlock::values(ElementType type) {
    return ggml_blck_size(ggml::TypeMap::of(type));
}

}  // namespace luci
