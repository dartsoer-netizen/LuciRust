#pragma once

#include <string.h>  // sigabbrev_np, of glibc
#include <sys/wait.h>

#include <format>
#include <string>

namespace luci::testing {

// How a process ended, from the status that waitpid gave for it.
class Ending {
public:
    explicit Ending(int status) noexcept : status_(status) {}

    bool exited_with(int code) const noexcept {
        return WIFEXITED(status_) && WEXITSTATUS(status_) == code;
    }

    std::string cause() const {
        if (!WIFSIGNALED(status_)) {
            return std::format("ended early with code {}", WEXITSTATUS(status_));
        }
        const int signal = WTERMSIG(status_);
        // Real-time signals have no name.
        if (::sigabbrev_np(signal) == nullptr) {
            return std::format("killed by signal {}", signal);
        }
        return std::format("killed by SIG{}{}", ::sigabbrev_np(signal),
                           WCOREDUMP(status_) ? " (core dumped)" : "");
    }

private:
    int status_;
};

}  // namespace luci::testing
