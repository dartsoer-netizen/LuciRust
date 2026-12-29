#pragma once

#include <luci/graph/result.h>
#include <luci/inkling2/step_graph.h>
#include <luci/inkling2/target_key.h>

#include <concepts>
#include <cstddef>
#include <functional>
#include <map>
#include <utility>

namespace luci::inkling2 {

// The compiled graphs by key. It keeps every graph it built.
class GraphCache {
public:
    // The graph of `key`, made by `build` if there is none yet. It is borrowed
    // from the cache and lives as long as the cache.
    template <std::invocable Build>
    Result<std::reference_wrapper<StepGraph>> find_or_build(const TargetKey & key,
                                                            Build build) {
        if (const auto found = graphs_.find(key); found != graphs_.end()) {
            return std::ref(found->second);
        }
        Result<StepGraph> built = build();
        if (!built) {
            return built.error();
        }
        ++builds_;
        return std::ref(graphs_.emplace(key, std::move(*built)).first->second);
    }

    std::size_t builds() const { return builds_; }

private:
    std::map<TargetKey, StepGraph> graphs_;
    std::size_t builds_ = 0;
};

}  // namespace luci::inkling2
