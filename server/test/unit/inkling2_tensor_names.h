// SPDX-License-Identifier: Apache-2.0
//
// Stable names for the persistent tensors of a loaded Inkling2 model.
//
// Tensors read from GGUF / safetensors carry their file names, but tensors the
// loader and the cache create (fused projections, Q8 routers, F16 loop
// controllers, KV caches, conv states, tree-cache planes, ...) have none, and
// ggml names them leaf_<n> / node_<n> by position the first time a graph uses
// them. A graph fingerprint then cannot tell layer 3's KV cache from layer 5's.
//
// name_inkling2_tensors() gives every such tensor a name derived from the
// struct field and index that hold it (blk.5.wqgrs, loop.2.ctrl_down.k,
// cache.k.3, tree.prefix_k.7, ...). It only renames tensors whose name is empty
// or ggml-generated; file names are kept. Test code only: nothing here changes
// what the graph builders do.

#pragma once

#include "inkling2_cache.h"
#include "inkling2_internal.h"

#include <string>
#include <vector>

namespace luce_test::inkling2_fp {

// True for an empty name, a ggml auto-name (leaf_12, node_3) and the names ggml
// derives from them for views (" (view)", "leaf_12 (reshaped)", ...).
bool is_auto_tensor_name(const std::string & name);

// Names every unnamed / auto-named persistent tensor of `w` and `cache`.
void name_inkling2_tensors(luce::common::Inkling2Weights & w, luce::common::Inkling2Cache & cache);

// Tensors in the model's and the cache's ggml contexts that still have an empty
// or auto name, as "<context>#<index> <type> <ne>"; empty when every tensor is named.
std::vector<std::string> unnamed_inkling2_tensors(const luce::common::Inkling2Weights & w,
                                                  const luce::common::Inkling2Cache & cache);

} // namespace luce_test::inkling2_fp
