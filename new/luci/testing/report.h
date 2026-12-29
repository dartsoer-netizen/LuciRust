#pragma once

#include <luci/graph/result.h>
#include <luci/testing/file_descriptor.h>
#include <luci/testing/system.h>

#include <cstddef>
#include <format>
#include <string>
#include <string_view>
#include <utility>

namespace luci::testing {

// What the child tells the parent. On the pipe a record is this letter, a text
// and a zero byte.
enum class Record : char {
    case_started = 'c',  // the text is the name of the case
    cases_ended = 'e',
    passed = 'p',
    failed = 'f',
};

// The child's end of the reports.
class Reporter {
public:
    explicit Reporter(FileDescriptor out) noexcept : out_(std::move(out)) {}

    Result<void> case_started(std::string_view name) { return send(Record::case_started, name); }
    Result<void> cases_ended() { return send(Record::cases_ended, {}); }
    Result<void> passed() { return send(Record::passed, {}); }
    Result<void> failed() { return send(Record::failed, {}); }

private:
    Result<void> send(Record record, std::string_view text) {
        std::string bytes(1, static_cast<char>(record));
        bytes += text;
        bytes += '\0';
        return System::write(out_, bytes);
    }

    FileDescriptor out_;
};

// What the parent knows of the child from the reports it has read.
class Progress {
public:
    // The bytes may end inside a record.
    void add(std::string_view bytes) {
        unread_ += bytes;
        for (std::size_t end = unread_.find('\0'); end != std::string::npos;
             end = unread_.find('\0')) {
            take(std::string_view(unread_).substr(0, end));
            unread_.erase(0, end + 1);
        }
    }

    // Where the child is, for the line that says how it ended.
    const std::string & place() const noexcept { return place_; }
    bool passed() const noexcept { return result_ == Record::passed; }
    bool failed() const noexcept { return result_ == Record::failed; }

private:
    void take(std::string_view record) {
        if (record.empty()) {
            return;
        }
        const auto kind = static_cast<Record>(record.front());
        if (kind == Record::case_started) {
            place_ = std::format("case {}", record.substr(1));
        } else if (kind == Record::cases_ended) {
            place_ = "after the cases";
        } else {
            result_ = kind;
        }
    }

    std::string unread_;
    std::string place_ = "before the first case";
    // The last result of the child, case_started until there is one.
    Record result_ = Record::case_started;
};

}  // namespace luci::testing
