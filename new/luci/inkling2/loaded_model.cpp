#include <luci/inkling2/loaded_model.h>

namespace luci::inkling2 {

Result<LoadedModel> LoadedModel::load(Backend & backend, const std::filesystem::path & path,
                                      const CacheSettings & settings) {
    Result<Inkling2Model> model = Inkling2Model::load(backend, path);
    if (!model) {
        return model.error();
    }
    Result<KvStorage> kv = KvStorage::allocate(backend, model->config(), model->schedule(),
                                               settings, backend.free_memory());
    if (!kv) {
        return kv.error();
    }
    return LoadedModel(std::move(*model), Workspace(std::move(*kv)));
}

}  // namespace luci::inkling2
