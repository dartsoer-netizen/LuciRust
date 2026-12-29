#include <luci/inkling2/engine.h>

namespace luci::inkling2 {

Result<Engine> Engine::load(Backend backend, const std::filesystem::path & path,
                            const CacheSettings & settings) {
    Result<LoadedModel> loaded = LoadedModel::load(backend, path, settings);
    if (!loaded) {
        return loaded.error();
    }
    return Engine(std::move(backend), std::move(*loaded));
}

}  // namespace luci::inkling2
