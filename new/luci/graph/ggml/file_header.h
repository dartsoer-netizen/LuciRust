#pragma once

#include <luci/graph/file_tensor.h>
#include <luci/graph/result.h>

#include <cstdint>
#include <filesystem>
#include <memory>
#include <optional>
#include <string>
#include <string_view>
#include <vector>

struct gguf_context;
struct ggml_context;

namespace luci::ggml {

// Wraps a gguf_context: the header of a GGUF file, without element data.
// A getter fails if the key is missing or has another type.
class FileHeader {
public:
    static Result<FileHeader> open(const std::filesystem::path & path);

    bool has(std::string_view key) const;
    Result<std::uint32_t> u32(std::string_view key) const;
    Result<float> f32(std::string_view key) const;
    Result<std::string> text(std::string_view key) const;
    Result<std::vector<bool>> flags(std::string_view key) const;
    // An array of 32 bit integers.
    Result<std::vector<std::uint32_t>> u32s(std::string_view key) const;

    std::int64_t tensors() const;
    // Fails if its type has no ElementType.
    Result<FileTensor> tensor(std::int64_t index) const;
    std::string tensor_name(std::int64_t index) const;
    // Where its data ends, from the start of the file.
    std::size_t tensor_end(std::int64_t index) const;
    std::optional<std::int64_t> find(std::string_view name) const;

private:
    class Deleter {
    public:
        void operator()(gguf_context * header) const;
        void operator()(ggml_context * context) const;
    };
    using Header = std::unique_ptr<gguf_context, Deleter>;
    using Infos = std::unique_ptr<ggml_context, Deleter>;

    FileHeader(Header header, Infos infos) : header_(std::move(header)), infos_(std::move(infos)) {}
    Result<std::int64_t> key_of(std::string_view key, int type) const;

    Header header_;
    Infos infos_;  // the shapes of the tensors
};

}  // namespace luci::ggml
