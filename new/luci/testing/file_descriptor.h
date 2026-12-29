#pragma once

#include <unistd.h>

#include <utility>

namespace luci::testing {

// An open file descriptor, or none. Its only owner closes it.
class FileDescriptor {
public:
    FileDescriptor() noexcept = default;
    explicit FileDescriptor(int number) noexcept : number_(number) {}
    FileDescriptor(const FileDescriptor &) = delete;
    FileDescriptor & operator=(const FileDescriptor &) = delete;
    FileDescriptor(FileDescriptor && other) noexcept
        : number_(std::exchange(other.number_, none)) {}
    FileDescriptor & operator=(FileDescriptor && other) noexcept {
        std::swap(number_, other.number_);
        return *this;
    }
    ~FileDescriptor() {
        if (number_ != none) {
            ::close(number_);
        }
    }

    // For the system calls, which do not close it. Negative if there is none.
    int number() const noexcept { return number_; }

private:
    static constexpr int none = -1;

    int number_ = none;
};

}  // namespace luci::testing
