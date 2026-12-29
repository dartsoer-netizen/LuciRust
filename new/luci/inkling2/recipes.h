#pragma once

#include <luci/graph/file_tensor.h>
#include <luci/graph/result.h>
#include <luci/graph/shape.h>
#include <luci/graph/tensor_recipe.h>
#include <luci/graph/weight_file.h>

#include <string>
#include <utility>
#include <vector>

namespace luci::inkling2 {

// What a tensor of the file may hold.
enum class Holds {
    // A vector or table that kernels read as f32.
    f32,
    // A matrix of any type, quantized or not.
    matrix,
};

// A tensor that a file must have.
class Wanted {
public:
    Wanted(std::string name, const Shape & shape, Holds holds)
        : name_(std::move(name)), shape_(shape), holds_(holds) {}

    const std::string & name() const { return name_; }
    const Shape & shape() const { return shape_; }
    Holds holds() const { return holds_; }

private:
    std::string name_;
    Shape shape_;
    Holds holds_;
};

// Lists the tensors that one part loads.
class Recipes {
public:
    explicit Recipes(const WeightFile & file) : file_(file) {}

    // The tensors of the file, in order, if all are there as wanted.
    Result<std::vector<FileTensor>> find(const std::vector<Wanted> & wanted) const;
    // One of them.
    Result<FileTensor> find_one(const Wanted & wanted) const;
    // Finds them and lists each as it is, under its own name.
    Result<void> keep(const std::vector<Wanted> & wanted);

    void keep(const FileTensor & tensor);
    // The rows of `parts`, which have one type and one width.
    void join(const std::string & name, std::vector<FileTensor> parts);
    // The bytes of `parts` in a tensor of `shape`.
    void stack(const std::string & name, const Shape & shape, std::vector<FileTensor> parts);
    // The f32 `parts` as one q8_0 tensor. The width must be whole q8_0 blocks.
    void quantize(const std::string & name, const Shape & shape, std::vector<FileTensor> parts);
    void append(std::vector<TensorRecipe> others);

    std::vector<TensorRecipe> take() { return std::move(list_); }

private:
    const WeightFile & file_;  // borrowed from the caller
    std::vector<TensorRecipe> list_;
};

}  // namespace luci::inkling2
