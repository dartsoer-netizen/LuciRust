#pragma once

#include <luci/graph/operation.h>

namespace luci::inkling2::ops {

// Where the conv state of a step goes: over the one it reads, or into the ring
// of a verification.
enum class StateWrite : int { in_place = 1 };

// The channels of one convolution in the conv state.
class Channels {
public:
    Channels(int offset, StateWrite write) : offset_(offset), write_(write) {}
    int offset() const { return offset_; }
    int write_mode() const { return static_cast<int>(write_); }

private:
    int offset_;
    StateWrite write_;
};

// The short convolution. Sources: the input, the static taps, the conv state.
class Convolution : public Operation {
public:
    explicit Convolution(const Channels & channels) : channels_(channels) {}
    ggml_tensor * node(ggml_context * context,
                       std::span<ggml_tensor * const> sources) const override;

private:
    Channels channels_;
};

// The same and adds a residual. The residual is the fourth source.
class ConvolutionAdd : public Operation {
public:
    explicit ConvolutionAdd(const Channels & channels) : channels_(channels) {}
    ggml_tensor * node(ggml_context * context,
                       std::span<ggml_tensor * const> sources) const override;

private:
    Channels channels_;
};

// What a KV write needs besides its tensors.
class KvWrite {
public:
    KvWrite(int head_width, int heads, int window, float clip, float epsilon)
        : head_width_(head_width), heads_(heads), window_(window), clip_(clip),
          epsilon_(epsilon) {}
    int head_width() const { return head_width_; }
    int heads() const { return heads_; }
    int window() const { return window_; }  // 0 for global attention
    float clip() const { return clip_; }
    float epsilon() const { return epsilon_; }

private:
    int head_width_;
    int heads_;
    int window_;
    float clip_;
    float epsilon_;
};

enum class CacheSide : int { k = 0, v = 1 };

// The convolution of K or V with dynamic taps and the write into its cache.
// Sources: the input, the static taps, the conv state, the cache, the
// positions, the dynamic taps.
class ConvolutionKvWrite : public Operation {
public:
    ConvolutionKvWrite(const Channels & channels, const KvWrite & write, CacheSide side)
        : channels_(channels), write_(write), side_(side) {}
    ggml_tensor * node(ggml_context * context,
                       std::span<ggml_tensor * const> sources) const override;

private:
    Channels channels_;
    KvWrite write_;
    CacheSide side_;
};

// K and V without dynamic taps in one. Sources: K, V, their static taps, the
// conv state, the K cache, the V cache, the positions.
class ConvolutionKvWriteBoth : public Operation {
public:
    ConvolutionKvWriteBoth(const KvWrite & write, StateWrite state)
        : write_(write), state_(state) {}
    ggml_tensor * node(ggml_context * context,
                       std::span<ggml_tensor * const> sources) const override;

private:
    KvWrite write_;
    StateWrite state_;
};

}  // namespace luci::inkling2::ops
