#pragma once

#include <luci/graph/tensor.h>
#include <luci/graph/writable_tensor.h>

#include <span>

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

// What a KV write writes: the conv state and one cache.
class CacheTarget {
public:
    CacheTarget(const WritableTensor & conv_state, const WritableTensor & cache)
        : conv_state_(conv_state), cache_(cache) {}
    Tensor conv_state() const { return conv_state_.tensor(); }
    Tensor cache() const { return cache_.tensor(); }

private:
    WritableTensor conv_state_;
    WritableTensor cache_;
};

// The same for a write of K and V in one.
class CacheTargets {
public:
    CacheTargets(const WritableTensor & conv_state, const WritableTensor & k,
                 const WritableTensor & v)
        : conv_state_(conv_state), k_(k), v_(v) {}
    Tensor conv_state() const { return conv_state_.tensor(); }
    Tensor k() const { return k_.tensor(); }
    Tensor v() const { return v_.tensor(); }

private:
    WritableTensor conv_state_;
    WritableTensor k_;
    WritableTensor v_;
};

// The short convolution. Sources: the input, the static taps, the conv state.
class Convolution {
public:
    explicit Convolution(const Channels & channels) : channels_(channels) {}
    Tensor over(const Tensor & first, const Tensor & taps, const WritableTensor & state) const;

private:
    Channels channels_;
};

// The same and adds a residual. The residual is the fourth source.
class ConvolutionAdd {
public:
    explicit ConvolutionAdd(const Channels & channels) : channels_(channels) {}
    Tensor over(const Tensor & first, const Tensor & taps, const WritableTensor & state,
                const Tensor & residual) const;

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

// The convolution of K or V and the write into its cache. Sources: the input,
// the static taps, the conv state, the cache, the positions. `others` are the
// static taps and the positions. `taps` are the dynamic taps of a global layer,
// or NoSource.
class ConvolutionKvWrite {
public:
    ConvolutionKvWrite(const Channels & channels, const KvWrite & write, CacheSide side)
        : channels_(channels), write_(write), side_(side) {}
    Tensor over(const Tensor & first, std::span<const Tensor> others, const CacheTarget & target,
                const NodeSource & taps) const;

private:
    Channels channels_;
    KvWrite write_;
    CacheSide side_;
};

// K and V without dynamic taps in one. Sources: K, V, their static taps, the
// conv state, the K cache, the V cache, the positions. `others` are V, the two
// static taps and the positions.
class ConvolutionKvWriteBoth {
public:
    ConvolutionKvWriteBoth(const KvWrite & write, StateWrite state)
        : write_(write), state_(state) {}
    Tensor over(const Tensor & first, std::span<const Tensor> others,
                const CacheTargets & targets) const;

private:
    KvWrite write_;
    StateWrite state_;
};

}  // namespace luci::inkling2::ops
