#pragma once

#include <luci/graph/operation.h>

#include <cstdint>

namespace luci::inkling2::ops {

// Clips Q and the relative features and makes the relative table. Sources: Q,
// its clip weight, R, its clip weight, the positions (only with tau), the
// relative bias, the sink. The result is one vector: Q, then the table.
class ClipAndRelativeTable : public Operation {
public:
    // The sizes of one head, and the clip norms.
    class Sizes {
    public:
        Sizes(std::int64_t head_width, std::int64_t relative_width, std::int64_t heads)
            : head_width_(head_width), relative_width_(relative_width), heads_(heads) {}
        std::int64_t head_width() const { return head_width_; }
        std::int64_t relative_width() const { return relative_width_; }
        std::int64_t heads() const { return heads_; }

    private:
        std::int64_t head_width_;
        std::int64_t relative_width_;
        std::int64_t heads_;
    };
    class Clips {
    public:
        Clips(float q, float relative, float epsilon)
            : q_(q), relative_(relative), epsilon_(epsilon) {}
        float q() const { return q_; }
        float relative() const { return relative_; }
        float epsilon() const { return epsilon_; }

    private:
        float q_;
        float relative_;
        float epsilon_;
    };
    // How the clip norm grows with the position: not at all, or from `floor`.
    class Scaling {
    public:
        static Scaling none() { return Scaling(0, 0.0f); }
        static Scaling logarithmic(std::int64_t floor, float alpha) {
            return Scaling(floor, alpha);
        }
        bool reads_positions() const { return floor_ != 0; }
        std::int64_t floor() const { return floor_; }
        float alpha() const { return alpha_; }

    private:
        Scaling(std::int64_t floor, float alpha) : floor_(floor), alpha_(alpha) {}
        std::int64_t floor_;
        float alpha_;
    };

    ClipAndRelativeTable(const Sizes & sizes, const Clips & clips, const Scaling & scaling)
        : sizes_(sizes), clips_(clips), scaling_(scaling) {}
    ggml_tensor * node(ggml_context * context,
                       std::span<ggml_tensor * const> sources) const override;

private:
    Sizes sizes_;
    Clips clips_;
    Scaling scaling_;
};

// Attention over a KV cache with the relative table and the gate. Sources: Q,
// K cache, V cache, the table, the KV meta, the writes of K and of V, the gate.
class Attend : public Operation {
public:
    // `window` is 0 for global attention.
    Attend(int window, int relative_extent)
        : window_(window), relative_extent_(relative_extent) {}
    ggml_tensor * node(ggml_context * context,
                       std::span<ggml_tensor * const> sources) const override;

private:
    int window_;
    int relative_extent_;
};

}  // namespace luci::inkling2::ops
