#pragma once

#include <luci/graph/element_type.h>
#include <luci/graph/error.h>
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

// Writes a GGUF file (version 3, alignment 32) whose tensors are all zeros.
// The container is simple enough to write without ggml, which tests cannot see.
// Entries keep the order in which they are added.
class GgufFile {
public:
    void text(std::string_view key, std::string_view value);
    void number(std::string_view key, std::uint32_t value);
    void real(std::string_view key, float value);
    void flags(std::string_view key, const std::vector<bool> & values);
    // The elements of the first dimension must fill whole blocks of `type`.
    void tensor(std::string_view name, FileType type, const Shape & shape);

    bool write(const std::filesystem::path & path);
    const Error & error() const { return error_; }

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

    Bytes metadata_;
    Bytes tensors_;
    std::uint64_t entries_ = 0;
    std::uint64_t count_ = 0;
    std::uint64_t data_size_ = 0;
    Error error_;
};

}  // namespace luci::fixtures
