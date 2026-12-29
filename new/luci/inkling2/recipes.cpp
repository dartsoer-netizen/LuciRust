#include <luci/inkling2/recipes.h>

#include <iterator>

namespace luci::inkling2 {

Result<FileTensor> Recipes::find_one(const Wanted & wanted) const {
    auto found = file_.tensor(wanted.name());
    if (!found) {
        return found;
    }
    if (found->shape() != wanted.shape()) {
        return Error("the tensor " + wanted.name() + " has a wrong shape");
    }
    if (wanted.holds() == Holds::f32 && found->type() != ElementType::f32) {
        return Error("the tensor " + wanted.name() + " is not f32");
    }
    return found;
}

Result<std::vector<FileTensor>> Recipes::find(const std::vector<Wanted> & wanted) const {
    std::vector<FileTensor> tensors;
    for (const Wanted & one : wanted) {
        auto found = find_one(one);
        if (!found) {
            return found.error();
        }
        tensors.push_back(std::move(*found));
    }
    return tensors;
}

Result<void> Recipes::keep(const std::vector<Wanted> & wanted) {
    const auto found = find(wanted);
    if (!found) {
        return found.error();
    }
    for (const FileTensor & tensor : *found) {
        keep(tensor);
    }
    return {};
}

void Recipes::keep(const FileTensor & tensor) {
    stack(tensor.name(), tensor.shape(), {tensor});
}

void Recipes::join(const std::string & name, std::vector<FileTensor> parts) {
    std::int64_t rows = 0;
    for (const FileTensor & part : parts) {
        rows += part.shape().size(Axis::y);
    }
    const Shape shape(parts.front().shape().size(Axis::x), rows);
    stack(name, shape, std::move(parts));
}

void Recipes::stack(const std::string & name, const Shape & shape, std::vector<FileTensor> parts) {
    const ElementType type = parts.front().type();
    list_.emplace_back(name, type, shape, std::move(parts), Encoding::copy);
}

void Recipes::quantize(const std::string & name, const Shape & shape,
                       std::vector<FileTensor> parts) {
    list_.emplace_back(name, ElementType::q8_0, shape, std::move(parts), Encoding::q8_0);
}

void Recipes::append(std::vector<TensorRecipe> others) {
    list_.insert(list_.end(), std::make_move_iterator(others.begin()),
                 std::make_move_iterator(others.end()));
}

}  // namespace luci::inkling2
