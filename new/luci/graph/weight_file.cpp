#include <luci/graph/weight_file.h>

#include <span>
#include <system_error>

namespace luci {

std::vector<std::string> WeightFile::names() const {
    std::vector<std::string> names;
    names.reserve(static_cast<std::size_t>(header_.tensors()));
    for (std::int64_t index = 0; index < header_.tensors(); ++index) {
        names.push_back(header_.tensor_name(index));
    }
    return names;
}

Result<FileTensor> WeightFile::tensor(std::string_view name) const {
    const auto index = header_.find(name);
    if (!index) {
        return Error("the tensor " + std::string(name) + " is missing");
    }
    return header_.tensor(*index);
}

Result<std::vector<std::byte>> WeightFile::read(const FileTensor & tensor, std::size_t offset,
                                                std::size_t count) {
    // The stream gives chars; the copy to bytes costs little next to the disk.
    std::vector<char> chars(count);
    stream_.clear();
    stream_.seekg(static_cast<std::streamoff>(tensor.offset() + offset));
    stream_.read(chars.data(), static_cast<std::streamsize>(count));
    if (!stream_) {
        return Error("cannot read " + tensor.name());
    }
    const std::span<const std::byte> bytes = std::as_bytes(std::span(chars));
    return std::vector<std::byte>(bytes.begin(), bytes.end());
}

Result<WeightFile> WeightFile::open(const std::filesystem::path & path) {
    Result<ggml::FileHeader> header = ggml::FileHeader::open(path);
    if (!header) {
        return header.error();
    }
    std::ifstream stream(path, std::ios::binary);
    if (!stream) {
        return Error("cannot open " + path.string());
    }
    if (const Result<void> whole = complete(*header, path); !whole) {
        return whole.error();
    }
    return WeightFile(std::move(*header), std::move(stream));
}

// A tensor of an unsupported type fails when it is asked for, not here.
Result<void> WeightFile::complete(const ggml::FileHeader & header,
                                  const std::filesystem::path & path) {
    std::error_code failure;
    const auto size = std::filesystem::file_size(path, failure);
    for (std::int64_t index = 0; index < header.tensors(); ++index) {
        if (failure || header.tensor_end(index) > size) {
            return Error("the file is truncated: " + header.tensor_name(index) +
                         " is not complete");
        }
    }
    return {};
}

}  // namespace luci
