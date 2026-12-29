#pragma once

#include <luci/graph/element_type.h>
#include <luci/graph/result.h>
#include <luci/graph/shape.h>

#include <array>
#include <bit>
#include <cstdint>
#include <filesystem>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

namespace luci::fixtures {

// The type of a tensor in a file. The values are ggml's.
enum class FileType : std::uint32_t { f32 = 0, f16 = 1, q4_0 = 2, q8_0 = 8, iq4_nl = 20 };

// The values of the tensors in a written file.
enum class FileData {
    zeros,
    // Different in every tensor and finite if the tensor is f32.
    pattern,
    // The pattern with a small finite scale in every block, so that the values
    // of quantized tensors are finite too: for graphs that are computed.
    finite,
};

// Writes a GGUF file (version 3, alignment 32).
// The container is simple enough to write without ggml, which tests cannot see.
// Entries keep the order in which they are added.
class GgufFile {
public:
    explicit GgufFile(FileData data = FileData::zeros) : fill_(data) {}

    void text(std::string_view key, std::string_view value);
    void number(std::string_view key, std::uint32_t value);
    void real(std::string_view key, float value);
    void flags(std::string_view key, const std::vector<bool> & values);
    // An array of i32.
    void integers(std::string_view key, const std::vector<std::int32_t> & values);
    // The elements of the first dimension must fill whole blocks of `type`.
    void tensor(std::string_view name, FileType type, const Shape & shape);

    Result<void> write(const std::filesystem::path & path);

private:
    // Little-endian bytes, as GGUF stores them.
    class Bytes {
    public:
        void u8(std::uint8_t value) { raw(value); }
        void u32(std::uint32_t value) { raw(value); }
        void u64(std::uint64_t value) { raw(value); }
        void f32(float value) { raw(value); }
        void string(std::string_view value);
        void append(const Bytes & other) { data_ += other.data_; }
        void pad();
        const std::string & data() const { return data_; }

    private:
        template <class Value>
        void raw(Value value) {
            const auto bytes = std::bit_cast<std::array<char, sizeof(Value)>>(value);
            data_.append(bytes.data(), bytes.size());
        }

        std::string data_;
    };

    void key(std::string_view name, std::uint32_t value_type);
    void fill(FileType type, std::uint64_t bytes);

    Bytes metadata_;
    Bytes tensors_;
    std::uint64_t entries_ = 0;
    std::uint64_t count_ = 0;
    std::uint64_t data_size_ = 0;
    FileData fill_;
    std::string data_;
};

}  // namespace luci::fixtures
