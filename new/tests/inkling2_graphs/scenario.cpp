#include <tests/inkling2_graphs/scenario.h>

#include <fstream>
#include <iterator>
#include <vector>

namespace luci::fixtures {
namespace {

class Lines {
public:
    explicit Lines(std::string_view text) {
        while (!text.empty()) {
            const auto end = text.find('\n');
            lines_.push_back(text.substr(0, end));
            text.remove_prefix(end == std::string_view::npos ? text.size() : end + 1);
        }
    }

    std::size_t size() const { return lines_.size(); }
    std::string_view at(std::size_t line) const {
        return line < lines_.size() ? lines_.at(line) : std::string_view("<no line>");
    }

private:
    std::vector<std::string_view> lines_;  // views into the text of the caller
};

// A fixture file is a sequence of blocks, each started by a line with `first`
// as its first word. Lines that start with # belong to none.
class Blocks {
public:
    Blocks(std::string_view text, std::string_view first) : lines_(text), first_(first) {}

    // The block whose first line has the words "graph <index>".
    std::string of_graph(int index) const {
        const std::string wanted = " graph " + std::to_string(index) + " ";
        std::string block;
        bool inside = false;
        for (std::size_t i = 0; i < lines_.size(); ++i) {
            const std::string_view line = lines_.at(i);
            if (line.starts_with(first_)) {
                inside = (" " + std::string(line) + " ").find(wanted) != std::string::npos;
            }
            if (inside && !line.starts_with('#')) {
                block.append(line).push_back('\n');
            }
        }
        return block;
    }

private:
    Lines lines_;
    std::string_view first_;
};

// Describes where two different blocks first differ. The first line, which
// holds the counts, is reported only if all the others are equal.
class Difference {
public:
    Difference(std::string_view expected, std::string_view actual)
        : expected_(expected), actual_(actual) {}

    std::string text() const {
        const std::size_t line = first();
        if (line == expected_.size() && line == actual_.size()) {
            return " differ in line endings only";
        }
        return " at " + label(line) + "\n  expected: " + std::string(expected_.at(line)) +
               "\n  actual:   " + std::string(actual_.at(line));
    }

private:
    std::size_t first() const {
        const std::size_t end = std::max(expected_.size(), actual_.size());
        for (std::size_t i = 1; i < end; ++i) {
            if (expected_.at(i) != actual_.at(i)) {
                return i;
            }
        }
        return expected_.at(0) != actual_.at(0) ? 0 : expected_.size();
    }

    // The first word of the line, such as L3, N7 or U0.
    std::string label(std::size_t line) const {
        if (line == 0) {
            return "the first line";
        }
        const std::string_view shown =
            line < expected_.size() ? expected_.at(line) : actual_.at(line);
        return std::string(shown.substr(0, shown.find(' ')));
    }

    Lines expected_;
    Lines actual_;
};

}  // namespace

std::string Scenario::graph(int index) const {
    return Blocks(graphs_, "graph ").of_graph(index);
}

std::string Scenario::uploads(int index) const {
    return Blocks(uploads_, "uploads ").of_graph(index);
}

Result<void> Scenario::matches_graph(int index, std::string_view actual) const {
    const std::string expected = graph(index);
    const std::string what = "graph " + std::to_string(index);
    if (expected.empty()) {
        return Error(name_ + ": the fixture has no " + what);
    }
    return matches(what, expected, actual);
}

Result<void> Scenario::matches_uploads(int index, std::string_view actual) const {
    return matches("uploads of graph " + std::to_string(index), uploads(index), actual);
}

Result<void> Scenario::matches(const std::string & what, std::string_view expected,
                               std::string_view actual) const {
    if (expected == actual) {
        return {};
    }
    return Error(name_ + ": " + what + Difference(expected, actual).text());
}

Result<Scenario> Scenario::read(const std::filesystem::path & directory,
                                const std::string & name) {
    Result<std::string> graphs = contents(directory / (name + ".txt"));
    if (!graphs) {
        return graphs.error();
    }
    Result<std::string> uploads = contents(directory / (name + ".values.txt"));
    if (!uploads) {
        return uploads.error();
    }
    return Scenario(name, std::move(*graphs), std::move(*uploads));
}

Result<std::string> Scenario::contents(const std::filesystem::path & file) {
    std::ifstream stream(file, std::ios::binary);
    if (!stream) {
        return Error("cannot open the fixture " + file.string());
    }
    return std::string(std::istreambuf_iterator<char>(stream), {});
}

}  // namespace luci::fixtures
