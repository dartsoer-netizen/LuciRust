#include <luci/graph/ggml/file_header.h>

#include <luci/graph/ggml/type_map.h>

#include <ggml.h>
#include <gguf.h>
#include <algorithm>
#include <span>

namespace luci::ggml {

Result<FileHeader> FileHeader::open(const std::filesystem::path & path) {
    ggml_context * infos = nullptr;
    Header header(gguf_init_from_file(path.string().c_str(), {.no_alloc = true, .ctx = &infos}));
    Infos owned(infos);
    if (!header || !owned) {
        return Error("cannot read the GGUF header of " + path.string());
    }
    return FileHeader(std::move(header), std::move(owned));
}

Result<std::int64_t> FileHeader::key_of(std::string_view key, int type) const {
    const std::int64_t id = gguf_find_key(header_.get(), std::string(key).c_str());
    if (id < 0) {
        return Error("the key " + std::string(key) + " is missing");
    }
    if (gguf_get_kv_type(header_.get(), id) != type) {
        return Error("the key " + std::string(key) + " has a wrong type");
    }
    return id;
}

bool FileHeader::has(std::string_view key) const {
    return gguf_find_key(header_.get(), std::string(key).c_str()) >= 0;
}

Result<std::uint32_t> FileHeader::u32(std::string_view key) const {
    auto id = key_of(key, GGUF_TYPE_UINT32);
    if (!id) {
        return id.error();
    }
    return gguf_get_val_u32(header_.get(), *id);
}

Result<float> FileHeader::f32(std::string_view key) const {
    auto id = key_of(key, GGUF_TYPE_FLOAT32);
    if (!id) {
        return id.error();
    }
    return gguf_get_val_f32(header_.get(), *id);
}

Result<std::string> FileHeader::text(std::string_view key) const {
    auto id = key_of(key, GGUF_TYPE_STRING);
    if (!id) {
        return id.error();
    }
    return std::string(gguf_get_val_str(header_.get(), *id));
}

Result<std::vector<bool>> FileHeader::flags(std::string_view key) const {
    auto id = key_of(key, GGUF_TYPE_ARRAY);
    if (!id) {
        return id.error();
    }
    if (gguf_get_arr_type(header_.get(), *id) != GGUF_TYPE_BOOL) {
        return Error("the key " + std::string(key) + " is not an array of flags");
    }
    const std::span data(static_cast<const std::int8_t *>(gguf_get_arr_data(header_.get(), *id)),
                         gguf_get_arr_n(header_.get(), *id));
    return std::vector<bool>(data.begin(), data.end());
}

Result<std::vector<std::uint32_t>> FileHeader::u32s(std::string_view key) const {
    auto id = key_of(key, GGUF_TYPE_ARRAY);
    if (!id) {
        return id.error();
    }
    const gguf_type type = gguf_get_arr_type(header_.get(), *id);
    if (type != GGUF_TYPE_UINT32 && type != GGUF_TYPE_INT32) {
        return Error("the key " + std::string(key) + " is not an array of integers");
    }
    const void * data = gguf_get_arr_data(header_.get(), *id);
    const std::size_t count = gguf_get_arr_n(header_.get(), *id);
    if (type == GGUF_TYPE_INT32) {
        const std::span values(static_cast<const std::int32_t *>(data), count);
        if (std::ranges::any_of(values, [](std::int32_t value) { return value < 0; })) {
            return Error("the key " + std::string(key) + " holds a negative integer");
        }
    }
    const std::span values(static_cast<const std::uint32_t *>(data), count);
    return std::vector<std::uint32_t>(values.begin(), values.end());
}

std::int64_t FileHeader::tensors() const {
    return gguf_get_n_tensors(header_.get());
}

std::string FileHeader::tensor_name(std::int64_t index) const {
    return gguf_get_tensor_name(header_.get(), index);
}

std::size_t FileHeader::tensor_end(std::int64_t index) const {
    return gguf_get_data_offset(header_.get()) + gguf_get_tensor_offset(header_.get(), index) +
           gguf_get_tensor_size(header_.get(), index);
}

Result<FileTensor> FileHeader::tensor(std::int64_t index) const {
    const char * name = gguf_get_tensor_name(header_.get(), index);
    const ggml_tensor * info = ggml_get_tensor(infos_.get(), name);
    const auto type = TypeMap::element(gguf_get_tensor_type(header_.get(), index));
    if (info == nullptr || !type) {
        return Error("the tensor " + std::string(name) + " has an unsupported type");
    }
    const std::size_t offset = gguf_get_data_offset(header_.get()) +
                               gguf_get_tensor_offset(header_.get(), index);
    return FileTensor(name, *type, Shape(info->ne[0], info->ne[1], info->ne[2], info->ne[3]),
                      offset, gguf_get_tensor_size(header_.get(), index));
}

std::optional<std::int64_t> FileHeader::find(std::string_view name) const {
    const std::int64_t id = gguf_find_tensor(header_.get(), std::string(name).c_str());
    return id < 0 ? std::nullopt : std::optional(id);
}

void FileHeader::Deleter::operator()(gguf_context * header) const {
    gguf_free(header);
}

void FileHeader::Deleter::operator()(ggml_context * context) const {
    ggml_free(context);
}

}  // namespace luci::ggml
