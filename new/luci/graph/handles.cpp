#include <luci/graph/handles.h>

#include <ggml-cpp.h>

namespace luci {

void ContextDeleter::operator()(ggml_context * context) const {
    ggml_context_deleter{}(context);
}

void BackendDeleter::operator()(ggml_backend * backend) const {
    ggml_backend_deleter{}(backend);
}

}  // namespace luci
