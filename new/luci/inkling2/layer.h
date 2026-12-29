#pragma once

#include <luci/graph/stored_tensor.h>
#include <luci/inkling2/attention.h>
#include <luci/inkling2/experts.h>
#include <luci/inkling2/input_mix.h>

#include <cstddef>
#include <utility>
#include <vector>

namespace luci::inkling2 {

// The weights of one physical layer.
class Layer {
public:
    Layer(InputMix input_mix, Attention attention, Experts experts)
        : input_mix_(std::move(input_mix)),
          attention_(std::move(attention)),
          experts_(std::move(experts)) {}

    const Attention & attention() const { return attention_; }
    std::vector<StoredTensor> tensors() const {
        std::vector<StoredTensor> all = experts_.tensors();
        all.insert(all.end(), input_mix_.tensors().begin(), input_mix_.tensors().end());
        all.insert(all.end(), attention_.tensors().begin(), attention_.tensors().end());
        return all;
    }
    std::size_t memory() const {
        return input_mix_.memory() + attention_.memory() + experts_.memory();
    }

private:
    InputMix input_mix_;
    Attention attention_;
    Experts experts_;
};

}  // namespace luci::inkling2
