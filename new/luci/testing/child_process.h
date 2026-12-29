#pragma once

#include <luci/graph/result.h>
#include <luci/testing/ending.h>
#include <luci/testing/system.h>

#include <sys/types.h>

#include <optional>

namespace luci::testing {

// A forked child. One that has not been waited for is killed and waited for
// when this goes.
class ChildProcess {
public:
    explicit ChildProcess(pid_t id) noexcept : id_(id) {}
    ChildProcess(const ChildProcess &) = delete;
    ChildProcess & operator=(const ChildProcess &) = delete;
    ChildProcess(ChildProcess &&) = delete;
    ChildProcess & operator=(ChildProcess &&) = delete;
    ~ChildProcess() {
        // A destructor has nobody to give an Error to.
        if (!ending_ && System::kill(id_)) {
            static_cast<void>(System::wait(id_, Wait::until_ended));
        }
    }

    // How the child ended, empty while it runs.
    Result<std::optional<Ending>> look() {
        if (!ending_) {
            const Result<std::optional<Ending>> ended = System::wait(id_, Wait::only_look);
            if (!ended) {
                return ended.error();
            }
            ending_ = *ended;
        }
        return ending_;
    }

private:
    pid_t id_;
    std::optional<Ending> ending_;
};

}  // namespace luci::testing
