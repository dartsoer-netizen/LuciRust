#include <luci/graph/recorder.h>

#include <luci/graph/graph.h>

#include <iomanip>
#include <sstream>
#include <string_view>
#include <unordered_map>
#include <vector>

namespace luci {
namespace {

class Hex {
public:
    // A 32-bit word and a 64-bit hash, with leading zeros.
    static std::string word(std::uint32_t value) { return of(value, word_digits); }
    static std::string hash(std::uint64_t value) { return of(value, hash_digits); }

private:
    static constexpr int word_digits = 8;
    static constexpr int hash_digits = 16;

    static std::string of(std::uint64_t value, int digits) {
        std::ostringstream text;
        text << std::hex << std::setfill('0') << std::setw(digits) << value;
        return text.str();
    }
};

// A tensor name as one word: bytes outside [A-Za-z0-9._-] become %XX.
class Name {
public:
    static std::string of(const Tensor & tensor) {
        std::string word;
        for (const char byte : tensor.name()) {
            if (plain(byte)) {
                word += byte;
            } else {
                word += escaped(static_cast<unsigned char>(byte));
            }
        }
        return word.empty() ? "-" : word;
    }

private:
    static bool plain(char byte) {
        return (byte >= 'a' && byte <= 'z') || (byte >= 'A' && byte <= 'Z') ||
               (byte >= '0' && byte <= '9') || byte == '.' || byte == '_' || byte == '-';
    }
    static std::string escaped(unsigned char byte) {
        constexpr std::string_view digits = "0123456789ABCDEF";
        constexpr unsigned digit_bits = 4U;
        constexpr unsigned low_digit = 0xFU;
        const unsigned value = byte;
        return {'%', digits.at(value >> digit_bits), digits.at(value & low_digit)};
    }
};

// Where each leaf and node of a graph is: L<i> or N<i>.
class References {
public:
    References(const std::vector<Tensor> & leafs, const std::vector<Tensor> & nodes) {
        for (std::size_t i = 0; i < leafs.size(); ++i) {
            add(leafs.at(i), "L" + std::to_string(i));
        }
        for (std::size_t i = 0; i < nodes.size(); ++i) {
            add(nodes.at(i), "N" + std::to_string(i));
        }
    }

    // A tensor that a node points to but that is not in the graph is written by
    // name, so that it shows up as a difference.
    std::string source(const Tensor & tensor) const {
        const auto place = places_.find(tensor.identity());
        return place == places_.end() ? "X:" + Name::of(tensor) : place->second.first;
    }

    // The name guards against a freed tensor whose address was used again.
    std::string target(std::uintptr_t tensor, const std::string & name) const {
        const auto place = places_.find(tensor);
        const bool found = place != places_.end() && place->second.second == name;
        return found ? place->second.first : "-";
    }

private:
    void add(const Tensor & tensor, const std::string & place) {
        places_.emplace(tensor.identity(), std::pair(place, Name::of(tensor)));
    }

    // Place and name of each tensor.
    std::unordered_map<std::uintptr_t, std::pair<std::string, std::string>> places_;
};

// The words of one line about one tensor.
class TensorText {
public:
    explicit TensorText(const Tensor & tensor) : tensor_(tensor) {}

    std::string leaf(std::size_t index) const {
        return "L" + std::to_string(index) + " " + Name::of(tensor_) + " " +
               std::string(tensor_.type_name()) + " " + list(tensor_.shape().sizes()) + "\n";
    }

    std::string node(std::size_t index, const References & references) const {
        return "N" + std::to_string(index) + " " + std::string(tensor_.operation()) +
               " p=" + parameters() + " " + std::string(tensor_.type_name()) +
               " ne=" + list(tensor_.shape().sizes()) + " nb=" + list(tensor_.strides()) +
               " offs=" + std::to_string(tensor_.view_offset()) +
               " vs=" + view(references) +
               " src=" + sources(references) + "\n";
    }

private:
    template <class Values>
    static std::string list(const Values & values) {
        std::string text;
        for (const auto value : values) {
            text += (text.empty() ? "" : ",") + std::to_string(value);
        }
        return text;
    }

    // op_params as 32-bit words, up to the last one that is not zero.
    std::string parameters() const {
        std::span<const std::int32_t> words = tensor_.parameters();
        while (!words.empty() && words.back() == 0) {
            words = words.first(words.size() - 1);
        }
        std::string text;
        for (const std::int32_t word : words) {
            text += (text.empty() ? "" : ".") + Hex::word(static_cast<std::uint32_t>(word));
        }
        return text.empty() ? "-" : text;
    }

    std::string view(const References & references) const {
        const auto viewed = tensor_.view_source();
        return viewed ? references.source(*viewed) : "-";
    }

    std::string sources(const References & references) const {
        std::string text;
        for (int i = 0; i < tensor_.sources(); ++i) {
            const auto source = tensor_.source(i);
            text += (i == 0 ? "" : ",") + (source ? references.source(*source) : "-");
        }
        return text.empty() ? "-" : text;
    }

    Tensor tensor_;
};

}  // namespace

Recorder::Write::Write(const Tensor & tensor, std::size_t offset,
                       std::span<const std::byte> bytes)
    : tensor_(tensor.identity()),
      name_(Name::of(tensor)),
      offset_(offset),
      size_(bytes.size()),
      hash_(hash(bytes)) {}

// FNV-1a, 64 bits. The start value is the fixtures' one, not the published one.
std::uint64_t Recorder::Write::hash(std::span<const std::byte> bytes) {
    // FNV-1a. The basis lacks the last digit of the published one; the recorded
    // graphs hold hashes made with it.
    constexpr std::uint64_t fnv_basis = 1469598103934665603ULL;
    constexpr std::uint64_t fnv_prime = 1099511628211ULL;
    std::uint64_t value = fnv_basis;
    for (const std::byte byte : bytes) {
        value = (value ^ std::to_integer<std::uint64_t>(byte)) * fnv_prime;
    }
    return value;
}

std::string Recorder::Write::line(int number, const std::string & reference) const {
    return "U" + std::to_string(number) + " " + reference + " " + name_ +
           " off=" + std::to_string(offset_) + " size=" + std::to_string(size_) +
           " fnv=" + Hex::hash(hash_) + "\n";
}

void Recorder::upload(const Tensor & tensor, std::size_t offset,
                      std::span<const std::byte> bytes) {
    pending_.emplace_back(tensor, offset, bytes);
}

Recording Recorder::record(const Graph & graph) {
    const std::vector<Tensor> leafs = graph.nodes().leafs();
    const std::vector<Tensor> nodes = graph.nodes().nodes();
    const References references(leafs, nodes);
    const std::string index = std::to_string(graphs_++);

    std::string text = "graph " + index + " leafs " + std::to_string(leafs.size()) + " nodes " +
                       std::to_string(nodes.size()) + "\n";
    for (std::size_t i = 0; i < leafs.size(); ++i) {
        text += TensorText(leafs.at(i)).leaf(i);
    }
    for (std::size_t i = 0; i < nodes.size(); ++i) {
        text += TensorText(nodes.at(i)).node(i, references);
    }

    std::string uploads;
    if (!pending_.empty()) {
        uploads = "uploads " + std::to_string(pending_.size()) + " graph " + index + "\n";
        for (const Write & write : pending_) {
            uploads += write.line(uploads_++, references.target(write.tensor(), write.name()));
        }
        pending_.clear();
    }
    return Recording(std::move(text), std::move(uploads));
}

}  // namespace luci
