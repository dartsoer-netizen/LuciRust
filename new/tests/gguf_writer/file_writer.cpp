#include <tests/gguf_writer/file_writer.h>

#include <bit>
#include <fstream>

namespace luci::fixtures {
namespace {

static_assert(std::endian::native == std::endian::little);

constexpr std::uint32_t uint32_value = 4;
constexpr std::uint32_t float32_value = 6;
constexpr std::uint32_t bool_value = 7;
constexpr std::uint32_t int32_value = 5;
constexpr std::uint32_t string_value = 8;
constexpr std::uint32_t array_value = 9;
constexpr std::size_t alignment = 32;

// Values in one block of every quantized type, fixed by the format.
constexpr std::uint32_t block_length = 32;
// A quantized block is its f16 scale and then 8 or 4 bits for each value.
constexpr std::uint32_t scale_bytes = 2;
constexpr std::uint32_t q8_block_bytes = scale_bytes + block_length;
constexpr std::uint32_t q4_block_bytes = scale_bytes + block_length / 2;

// How ggml stores elements: in blocks of a fixed number of bytes.
class Blocks {
public:
    static std::uint64_t bytes(FileType type, std::int64_t elements) {
        const auto count = static_cast<std::uint64_t>(elements);
        switch (type) {
            case FileType::f32: return count * 4;
            case FileType::f16: return count * 2;
            case FileType::q8_0: return count / block_length * q8_block_bytes;
            case FileType::q4_0:
            case FileType::iq4_nl: return count / block_length * q4_block_bytes;
        }
        return 0;
    }

    // Bytes of one block, which starts with its f16 scale if it is quantized.
    static std::uint64_t block(FileType type) {
        return type == FileType::f16 ? 2 : bytes(type, block_length);
    }

    // Byte `place` of the f16 scale 2^-8.
    static char scale(std::uint64_t place) { return place == 0 ? '\x00' : '\x1c'; }

    static std::uint64_t aligned(std::uint64_t size) {
        return (size + alignment - 1) / alignment * alignment;
    }
};

}  // namespace

void GgufFile::Bytes::string(std::string_view value) {
    u64(value.size());
    data_.append(value);
}

void GgufFile::Bytes::pad() {
    data_.resize(Blocks::aligned(data_.size()));
}

void GgufFile::key(std::string_view name, std::uint32_t value_type) {
    metadata_.string(name);
    metadata_.u32(value_type);
    ++entries_;
}

void GgufFile::text(std::string_view name, std::string_view value) {
    key(name, string_value);
    metadata_.string(value);
}

void GgufFile::number(std::string_view name, std::uint32_t value) {
    key(name, uint32_value);
    metadata_.u32(value);
}

void GgufFile::real(std::string_view name, float value) {
    key(name, float32_value);
    metadata_.f32(value);
}

void GgufFile::flags(std::string_view name, const std::vector<bool> & values) {
    key(name, array_value);
    metadata_.u32(bool_value);
    metadata_.u64(values.size());
    for (const bool value : values) {
        metadata_.u8(value ? 1 : 0);
    }
}

void GgufFile::integers(std::string_view name, const std::vector<std::int32_t> & values) {
    key(name, array_value);
    metadata_.u32(int32_value);
    metadata_.u64(values.size());
    for (const std::int32_t value : values) {
        metadata_.u32(static_cast<std::uint32_t>(value));
    }
}

void GgufFile::tensor(std::string_view name, FileType type, const Shape & shape) {
    const auto sizes = shape.sizes();
    std::uint32_t dimensions = sizes.size();
    while (dimensions > 1 && sizes.at(dimensions - 1) == 1) {
        --dimensions;
    }
    tensors_.string(name);
    tensors_.u32(dimensions);
    for (const std::int64_t size : std::span(sizes).first(dimensions)) {
        tensors_.u64(static_cast<std::uint64_t>(size));
    }
    tensors_.u32(static_cast<std::uint32_t>(type));
    tensors_.u64(data_size_);
    const std::uint64_t size = Blocks::bytes(type, shape.elements());
    data_size_ += Blocks::aligned(size);
    fill(type, size);
    ++count_;
}

void GgufFile::fill(FileType type, std::uint64_t bytes) {
    if (fill_ == FileData::zeros) {
        data_.resize(data_size_, '\0');
        return;
    }
    if (type == FileType::f32) {
        for (std::uint64_t i = 0; i < bytes / 4; ++i) {
            const float value = static_cast<float>((i + count_) % 17) * 0.25f - 2.0f;
            const auto raw = std::bit_cast<std::array<char, 4>>(value);
            data_.append(raw.data(), raw.size());
        }
    } else {
        for (std::uint64_t i = 0; i < bytes; ++i) {
            const std::uint64_t place = i % Blocks::block(type);
            const auto value = static_cast<char>((i * 7 + count_ * 13) % 251);
            data_.push_back(fill_ == FileData::finite && place < 2 ? Blocks::scale(place) : value);
        }
    }
    data_.resize(data_size_, '\0');
}

Result<void> GgufFile::write(const std::filesystem::path & path) {
    Bytes head;
    for (const char letter : std::string_view("GGUF")) {
        head.u8(static_cast<std::uint8_t>(letter));
    }
    head.u32(3);
    head.u64(count_);
    head.u64(entries_);
    head.append(metadata_);
    head.append(tensors_);
    head.pad();

    std::ofstream stream(path, std::ios::binary);
    stream << head.data() << data_;
    stream.close();
    if (!stream) {
        return Error("cannot write " + path.string());
    }
    return {};
}

}  // namespace luci::fixtures
