#pragma once

#include <luci/graph/backend.h>
#include <luci/graph/result.h>
#include <luci/graph/stored_tensor.h>
#include <luci/graph/tensor_set.h>
#include <luci/inkling2/target_step.h>
#include <luci/inkling2/config.h>
#include <luci/inkling2/head.h>
#include <luci/inkling2/layer.h>
#include <luci/inkling2/loop_schedule.h>

#include <cstddef>
#include <filesystem>
#include <span>
#include <vector>

namespace luci::inkling2 {

// The weights and constants of one Inkling2 model on one device. Nothing
// changes after loading. Its graphs must be computed by the Backend that loaded
// it, which must outlive it.
class Inkling2Model {
public:
    // Reads a GGUF file and loads it onto the device of `backend`.
    static Result<Inkling2Model> load(Backend & backend, const std::filesystem::path & path);

    // `embedding` holds token_embd.weight and token_embd_norm.weight.
    Inkling2Model(Config config, LoopSchedule schedule, TensorSet embedding,
                  std::vector<Layer> layers, Head head);

    // The embeddings of the token `ids` with the input norm, [H, T].
    Tensor embed(TargetStep & step, const Tensor & ids) const;
    const Head & head() const { return head_; }
    const Config & config() const { return config_; }
    const LoopSchedule & schedule() const { return schedule_; }
    const Layer & layer(std::size_t index) const { return layers_.at(index); }
    std::span<const Layer> layers() const { return layers_; }
    // Every weight on the device.
    std::vector<StoredTensor> tensors() const;
    // Bytes of device memory.
    std::size_t memory() const;

private:
    Config config_;
    LoopSchedule schedule_;
    TensorSet embedding_;
    StoredTensor token_embedding_;
    StoredTensor token_norm_;
    std::vector<Layer> layers_;
    Head head_;
};

}  // namespace luci::inkling2
