#pragma once

#include <luci/graph/result.h>
#include <luci/testing/ending.h>
#include <luci/testing/file_descriptor.h>

#include <fcntl.h>
#include <signal.h>
#include <poll.h>
#include <sys/types.h>
#include <sys/wait.h>
#include <unistd.h>

#include <array>
#include <cerrno>
#include <chrono>
#include <cstddef>
#include <format>
#include <optional>
#include <span>
#include <string_view>
#include <system_error>
#include <utility>

namespace luci::testing {

// The two ends of a pipe.
class Pipe {
public:
    Pipe(FileDescriptor in, FileDescriptor out) noexcept
        : in_(std::move(in)), out_(std::move(out)) {}

    // Each end can be taken once: the pipe is left without it.
    FileDescriptor take_in() noexcept { return std::move(in_); }
    FileDescriptor take_out() noexcept { return std::move(out_); }

private:
    FileDescriptor in_;
    FileDescriptor out_;
};

enum class Wait { until_ended, only_look };

// The system calls of the test wrapper, with their failures as Errors. A call
// that a signal interrupts is made again.
class System {
public:
    static Result<Pipe> pipe() {
        std::array<int, 2> ends{};
        if (::pipe2(ends.data(), O_CLOEXEC) != 0) {
            return failure("pipe");
        }
        return Pipe(FileDescriptor(ends.front()), FileDescriptor(ends.back()));
    }

    // 0 in the child.
    static Result<pid_t> fork() {
        const pid_t child = ::fork();
        if (child < 0) {
            return failure("fork");
        }
        return child;
    }

    // Whether a read would not block, after at most this long. Without a
    // descriptor it only waits.
    static Result<bool> readable(const FileDescriptor & in, std::chrono::milliseconds limit) {
        pollfd watched{.fd = in.number(), .events = POLLIN, .revents = 0};
        const int ready = ::poll(&watched, 1, static_cast<int>(limit.count()));
        if (ready < 0 && errno != EINTR) {
            return failure("poll");
        }
        return ready > 0;
    }

    // How many bytes were read, 0 at the end of the data.
    static Result<std::size_t> read(const FileDescriptor & in, std::span<char> into) {
        ssize_t got = ::read(in.number(), into.data(), into.size());
        while (got < 0 && errno == EINTR) {
            got = ::read(in.number(), into.data(), into.size());
        }
        if (got < 0) {
            return failure("read");
        }
        return static_cast<std::size_t>(got);
    }

    static Result<void> write(const FileDescriptor & out, std::string_view bytes) {
        while (!bytes.empty()) {
            const ssize_t put = ::write(out.number(), bytes.data(), bytes.size());
            if (put < 0 && errno != EINTR) {
                return failure("write");
            }
            if (put > 0) {
                bytes.remove_prefix(static_cast<std::size_t>(put));
            }
        }
        return {};
    }

    // Empty if it was only looked, and the child still runs.
    static Result<std::optional<Ending>> wait(pid_t child, Wait how) {
        const int options = how == Wait::only_look ? WNOHANG : 0;
        const Waited waited = waitpid_repeated(child, options);
        if (waited.ended < 0) {
            return failure("wait");
        }
        if (waited.ended == 0) {
            return std::optional<Ending>();
        }
        return std::optional<Ending>(Ending(waited.status));
    }

    // Ends a child and waits until it is gone, for a destructor. It has nobody
    // to give an Error to, so a failure is dropped and no Error is built, which
    // could throw. No wait follows a failed kill, it might not return.
    static void end(pid_t child) noexcept {
        if (::kill(child, SIGKILL) == 0) {
            static_cast<void>(waitpid_repeated(child, 0));
        }
    }

    static Result<void> kill(pid_t child) {
        if (::kill(child, SIGKILL) != 0) {
            return failure("kill");
        }
        return {};
    }

private:
    // What waitpid returned, and the status that it gave.
    struct Waited {
        pid_t ended;
        int status;
    };

    // waitpid, made again after a signal. errno is that of the last call.
    static Waited waitpid_repeated(pid_t child, int options) noexcept {
        int status = 0;
        pid_t ended = ::waitpid(child, &status, options);
        while (ended < 0 && errno == EINTR) {
            ended = ::waitpid(child, &status, options);
        }
        return {ended, status};
    }

    static Error failure(std::string_view call) {
        return Error(std::format("{} failed: {}", call, std::system_category().message(errno)));
    }
};

}  // namespace luci::testing
