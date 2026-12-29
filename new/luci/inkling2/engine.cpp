#include <luci/inkling2/engine.h>

namespace luci::inkling2 {

Result<Engine> Engine::load(Backend backend, const std::filesystem::path & path,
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
    return Engine(std::move(backend), std::move(*model), Workspace(std::move(*kv)));
}

}  // namespace luci::inkling2
