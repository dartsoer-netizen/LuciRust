#pragma once

#include <luci/graph/tensor.h>
#include <luci/inkling2/ops/kv_pair.h>

#include <cstddef>
#include <cstdint>

namespace luci::inkling2::ops {

// Clips Q and the relative features and makes the relative table. The result is
// one vector: Q, then the table.
class ClipAndRelativeTable {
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

    // Q [head width * heads, tokens] and R with their clip weights, the positions
    // (the kernel reads them only with a logarithmic scaling), the relative bias
    // [head width, extent] and the sink.
    class Inputs {
    public:
        Inputs(const Tensor & q, const Tensor & q_clip, const Tensor & relative,
               const Tensor & relative_clip, const Tensor & positions, const Tensor & bias,
               const Tensor & sink)
            : q_(q), q_clip_(q_clip), relative_(relative), relative_clip_(relative_clip),
              positions_(positions), bias_(bias), sink_(sink) {}
        const Tensor & q() const { return q_; }
        const Tensor & q_clip() const { return q_clip_; }
        const Tensor & relative() const { return relative_; }
        const Tensor & relative_clip() const { return relative_clip_; }
        const Tensor & positions() const { return positions_; }
        const Tensor & bias() const { return bias_; }
        const Tensor & sink() const { return sink_; }

    private:
        Tensor q_;
        Tensor q_clip_;
        Tensor relative_;
        Tensor relative_clip_;
        Tensor positions_;
        Tensor bias_;
        Tensor sink_;
    };

    ClipAndRelativeTable(const Sizes & sizes, const Clips & clips, const Scaling & scaling)
        : sizes_(sizes), clips_(clips), scaling_(scaling) {}
    Tensor over(const Inputs & inputs) const;

private:
    enum class Parameter : std::uint8_t {
        head_width = 1,
        relative_width = 2,
        heads = 3,
        q_clip = 4,
        relative_clip = 5,
        epsilon = 6,
        scale_floor = 7,
        scale_alpha = 8,
    };

    Sizes sizes_;
    Clips clips_;
    Scaling scaling_;
};

// Attention over a KV cache with the relative table and the gate.
class Attend {
public:
    // Q [head width, heads, tokens], the K and V caches, the relative table, the
    // KV meta, the writes of K and V that come before the read, and the gate.
    class Inputs {
    public:
        Inputs(const Tensor & q, const KvPair & cache, const Tensor & table,
               const Tensor & meta, const KvPair & writes, const Tensor & gate)
            : q_(q), cache_(cache), table_(table), meta_(meta), writes_(writes), gate_(gate) {}
        const Tensor & q() const { return q_; }
        const KvPair & cache() const { return cache_; }
        const Tensor & table() const { return table_; }
        const Tensor & meta() const { return meta_; }
        const KvPair & writes() const { return writes_; }
        const Tensor & gate() const { return gate_; }

    private:
        Tensor q_;
        KvPair cache_;
        Tensor table_;
        Tensor meta_;
        KvPair writes_;
        Tensor gate_;
    };

    // `window` is 0 for global attention.
    Attend(int window, int relative_extent)
        : window_(window), relative_extent_(relative_extent) {}
    Tensor over(const Inputs & inputs) const;

private:
    enum class Parameter : std::uint8_t {
        window = 1,
        relative_extent = 2,
        partial = 3,
        sink = 4,
    };

    int window_;
    int relative_extent_;
};

}  // namespace luci::inkling2::ops
