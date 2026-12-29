#pragma once

#include <algorithm>
#include <luci/graph/tensor.h>

#include <span>
#include <vector>

namespace luci::inkling2 {

// The tokens of one chunk at one pass: the hidden state [H, T], the earlier
// blocks, and for the passes of the loop the state before the core and the
// blocks of the pass before.
class Stream {
public:
    explicit Stream(const Tensor & embedded)
        : hidden_(embedded), prelude_(embedded), bank_output_(embedded) {}

    Tensor hidden() const { return hidden_; }
    void advance(const Tensor & hidden) { hidden_ = hidden; }
    std::span<const Tensor> blocks() const { return blocks_; }
    void push_block(const Tensor & block) { blocks_.push_back(block); }

    // Keeps the state that every core pass starts from.
    void save_prelude() {
        prelude_ = hidden_;
        prelude_blocks_ = blocks_;
    }
    // Starts the next core pass: what the pass before made goes to the bank.
    void restart_pass() {
        // None, if the pass pushed at most one block.
        const std::size_t first = std::min(prelude_blocks_.size() + 1, blocks_.size());
        bank_.assign(blocks_.begin() + static_cast<std::ptrdiff_t>(first), blocks_.end());
        bank_output_ = hidden_;
        hidden_ = prelude_;
        blocks_ = prelude_blocks_;
    }
    // The output of the pass before and its blocks without the first one.
    Tensor bank_output() const { return bank_output_; }
    std::span<const Tensor> bank() const { return bank_; }

private:
    Tensor hidden_;
    std::vector<Tensor> blocks_;
    Tensor prelude_;
    std::vector<Tensor> prelude_blocks_;
    std::vector<Tensor> bank_;
    Tensor bank_output_;
};

}  // namespace luci::inkling2
