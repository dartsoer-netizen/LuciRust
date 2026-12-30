#include <luci/inkling2/model.h>

#include <luci/inkling2/kernel_limits.h>
#include <luci/inkling2/loader.h>

#include <utility>

namespace luci::inkling2 {

Result<Inkling2Model> Inkling2Model::load(Backend & backend, const std::filesystem::path & path) {
    auto file = WeightFile::open(path);
    if (!file) {
        return file.error();
    }
    auto config = Config::read(*file);
    if (!config) {
        return config.error();
    }
    // Before the weights are uploaded.
    if (backend.kind() == DeviceKind::gpu) {
        if (const Result<void> runs = KernelLimits::check_on_gpu(*config); !runs) {
            return runs.error();
        }
    }
    return Loader(backend, *file, *config).model();
}

Inkling2Model::Inkling2Model(Config config, LoopSchedule schedule, TensorSet embedding,
                             std::vector<Layer> layers, Head head)
    : config_(std::move(config)),
      schedule_(std::move(schedule)),
      embedding_(std::move(embedding)),
      token_embedding_(embedding_.at("token_embd.weight")),
      token_norm_(embedding_.at("token_embd_norm.weight")),
      layers_(std::move(layers)),
      head_(std::move(head)) {}

std::vector<StoredTensor> Inkling2Model::tensors() const {
    std::vector<StoredTensor> all(embedding_.tensors().begin(), embedding_.tensors().end());
    for (const Layer & layer : layers_) {
        const std::vector<StoredTensor> part = layer.tensors();
        all.insert(all.end(), part.begin(), part.end());
    }
    all.insert(all.end(), head_.tensors().begin(), head_.tensors().end());
    return all;
}

std::size_t Inkling2Model::memory() const {
    std::size_t bytes = embedding_.memory() + head_.memory();
    for (const Layer & layer : layers_) {
        bytes += layer.memory();
    }
    return bytes;
}

Tensor Inkling2Model::embed(TargetStep & step, const Tensor & ids) const {
    return step.rms_norm(step.use(token_embedding_).rows(ids), token_norm_);
}

}  // namespace luci::inkling2
