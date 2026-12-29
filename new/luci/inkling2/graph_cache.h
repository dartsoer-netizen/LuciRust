#pragma once

#include <luci/graph/result.h>
#include <luci/inkling2/step_graph.h>
#include <luci/inkling2/target_key.h>

#include <concepts>
#include <cstddef>
#include <map>
#include <type_traits>
#include <utility>

namespace luci::inkling2 {

// The compiled graphs by key. It keeps every graph it built.
class GraphCache {
public:
    // Calls `work` with the graph of `key`, made by `build` if there is none
    // yet, and returns what `work` returns, or why the graph was not built. The
    // graph stays in the cache.
    template <std::invocable Build, std::invocable<StepGraph &> Work>
    std::invoke_result_t<Work, StepGraph &> with_graph(const TargetKey & key, Build build,
                                                       Work work) {
        auto found = graphs_.find(key);
        if (found == graphs_.end()) {
            Result<StepGraph> built = build();
            if (!built) {
                return built.error();
            }
            ++builds_;
            found = graphs_.emplace(key, std::move(*built)).first;
        }
        return work(found->second);
    }

    std::size_t builds() const { return builds_; }

private:
    std::map<TargetKey, StepGraph> graphs_;
    std::size_t builds_ = 0;
};

}  // namespace luci::inkling2
