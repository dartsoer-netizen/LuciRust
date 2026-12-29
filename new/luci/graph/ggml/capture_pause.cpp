#include <luci/graph/ggml/capture_pause.h>

#ifdef LUCI_BACKEND_HIP
#include <ggml-cuda.h>
#endif

namespace luci::ggml {

GraphCapture CapturePause::switch_to([[maybe_unused]] GraphCapture capture) {
#ifdef LUCI_BACKEND_HIP
    const bool was_off =
        ggml_backend_cuda_set_graphs_disabled_override(capture == GraphCapture::off);
    return was_off ? GraphCapture::off : GraphCapture::on;
#else
    return GraphCapture::on;
#endif
}

}  // namespace luci::ggml
