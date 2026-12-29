#pragma once

#include <luci/graph/file_tensor.h>
#include <luci/graph/ggml/file_header.h>
#include <luci/graph/result.h>

#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <fstream>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

namespace luci {

// A file with metadata and weights (GGUF).
class WeightFile {
public:
    // An Error for a file that is not GGUF or is shorter than its tensors.
    static Result<WeightFile> open(const std::filesystem::path & path);

    // A metadata getter fails if the key is missing or has another type.
    bool has(std::string_view key) const { return header_.has(key); }
    Result<std::uint32_t> u32(std::string_view key) const { return header_.u32(key); }
    Result<float> f32(std::string_view key) const { return header_.f32(key); }
    Result<std::string> text(std::string_view key) const { return header_.text(key); }
    Result<std::vector<bool>> flags(std::string_view key) const { return header_.flags(key); }
    Result<std::vector<std::uint32_t>> u32s(std::string_view key) const {
        return header_.u32s(key);
    }

    std::vector<std::string> names() const;
    bool holds(std::string_view name) const { return header_.find(name).has_value(); }
    // Fails if there is no such tensor, or its type has no ElementType.
    Result<FileTensor> tensor(std::string_view name) const;
    // `count` bytes of the data of `tensor` from `offset`, as the stream gives
    // them: std::as_bytes views them as bytes.
    Result<std::vector<char>> read(const FileTensor & tensor, std::size_t offset,
                                   std::size_t count);

private:
    WeightFile(ggml::FileHeader header, std::ifstream stream)
        : header_(std::move(header)), stream_(std::move(stream)) {}
    static Result<void> complete(const ggml::FileHeader & header,
                                 const std::filesystem::path & path);

    ggml::FileHeader header_;
    std::ifstream stream_;
};

}  // namespace luci
