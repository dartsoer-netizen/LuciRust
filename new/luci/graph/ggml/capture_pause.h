#pragma once

namespace luci::ggml {

// Whether ggml may capture the graphs this thread computes into HIP graphs.
enum class GraphCapture { on, off };

// Capture is off on this thread while one of these lives, then as it was before.
// For a graph that is computed once: ggml knows a graph by the address of its
// first node, so it takes a graph at the address of a freed one for a repeated
// one and captures it, which is slow. The CPU build captures nothing.
class CapturePause {
public:
    CapturePause() : before_(switch_to(GraphCapture::off)) {}
    ~CapturePause() { switch_to(before_); }

    CapturePause(const CapturePause &) = delete;
    CapturePause & operator=(const CapturePause &) = delete;
    CapturePause(CapturePause &&) = delete;
    CapturePause & operator=(CapturePause &&) = delete;

private:
    // Returns the state it replaces.
    static GraphCapture switch_to(GraphCapture capture);

    GraphCapture before_;
};

}  // namespace luci::ggml
