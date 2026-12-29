#pragma once

#include <luci/graph/result.h>
#include <luci/testing/child_process.h>
#include <luci/testing/ending.h>
#include <luci/testing/file_descriptor.h>
#include <luci/testing/report.h>
#include <luci/testing/system.h>

#include <sys/types.h>

#include <array>
#include <chrono>
#include <cstddef>
#include <cstdio>
#include <cstdlib>
#include <format>
#include <iostream>
#include <optional>
#include <string_view>
#include <thread>
#include <utility>

namespace luci::testing {

// The parent's side: waits for the child and judges how it ended.
class Watch {
    using Clock = std::chrono::steady_clock;

public:
    // Takes over the child, which it kills if it still runs at the limit.
    Watch(pid_t child, FileDescriptor reports, std::chrono::milliseconds limit)
        : child_(child), reports_(std::move(reports)), limit_(limit),
          deadline_(Clock::now() + limit) {}

    // The exit code of the test.
    int verdict() {
        const Result<std::optional<Ending>> followed = follow();
        if (!followed) {
            std::cerr << "test wrapper: " << followed.error().message() << '\n';
            return 1;
        }
        const std::optional<Ending> & ending = *followed;
        if (!ending) {
            std::cerr << std::format("{}: still running after the time limit of {}\n",
                                     progress_.place(), limit_);
            return 1;
        }
        if (progress_.passed() && ending->exited_with(0)) {
            return 0;
        }
        // After a failed case that left as it should, the child has said why.
        if (!progress_.failed() || !ending->exited_with(1)) {
            std::cerr << progress_.place() << ": " << ending->cause() << '\n';
        }
        return 1;
    }

private:
    // Reads the reports until the child ends. Empty if the limit came first.
    Result<std::optional<Ending>> follow() {
        while (true) {
            // Looked at before the reading, so that all of an ended child is read.
            const Result<std::optional<Ending>> ending = child_.look();
            if (!ending) {
                return ending.error();
            }
            const Result<void> read = read_reports();
            if (!read) {
                return read.error();
            }
            if (*ending || Clock::now() >= deadline_) {
                return *ending;
            }
            const Result<bool> waited = System::readable(reports_, look_interval);
            if (!waited) {
                return waited.error();
            }
        }
    }

    // What is in the pipe now.
    Result<void> read_reports() {
        std::array<char, read_bytes> bytes{};
        while (reports_.number() >= 0) {
            const Result<bool> ready = System::readable(reports_, std::chrono::milliseconds(0));
            if (!ready) {
                return ready.error();
            }
            if (!*ready) {
                break;
            }
            const Result<std::size_t> got = System::read(reports_, bytes);
            if (!got) {
                return got.error();
            }
            if (*got == 0) {
                reports_ = FileDescriptor();
            } else {
                progress_.add(std::string_view(bytes.data(), *got));
            }
        }
        return {};
    }

    static constexpr std::size_t read_bytes = 256;
    // How often the child is looked at while it says nothing.
    static constexpr std::chrono::milliseconds look_interval{10};

    ChildProcess child_;
    FileDescriptor reports_;
    Progress progress_;
    std::chrono::milliseconds limit_;
    Clock::time_point deadline_;
};

// Runs a test in a child process, so that no way of ending it passes for
// success. It has to be called before the process has threads or a GPU.
class Isolation {
public:
    // body runs in the child, reports its cases and returns whether all held.
    // Returns, in both processes, the exit code of the program.
    template <class Body>
    static int run(std::chrono::milliseconds limit, Body body) {
        Result<Pipe> pipe = System::pipe();
        if (!pipe) {
            return broken(pipe.error());
        }
        // Nothing is written to it: its end tells the child that the parent ended.
        Result<Pipe> life = System::pipe();
        if (!life) {
            return broken(life.error());
        }
        // What is still buffered would be written by both processes.
        std::cout.flush();
        std::cerr.flush();
        if (std::fflush(nullptr) != 0) {
            return broken(Error("flush failed"));
        }
        const Result<pid_t> child = System::fork();
        if (!child) {
            return broken(child.error());
        }
        if (*child == 0) {
            return as_child(std::move(*pipe), std::move(*life), std::move(body));
        }
        // The parent does not write: its end goes here.
        static_cast<void>(pipe->take_out());
        static_cast<void>(life->take_in());
        // Held until the child has ended.
        const FileDescriptor alive = life->take_out();
        return Watch(*child, pipe->take_in(), limit).verdict();
    }

private:
    template <class Body>
    static int as_child(Pipe pipe, Pipe life, Body body) {
        // With this end open the child would never see the end of the pipe.
        static_cast<void>(life.take_out());
        end_with_parent(life.take_in());
        static_cast<void>(pipe.take_in());
        Reporter reporter(pipe.take_out());
        const bool held = body(reporter);
        const Result<void> told = held ? reporter.passed() : reporter.failed();
        if (!told) {
            return broken(told.error());
        }
        return held ? 0 : 1;
    }

    // Ends this process when the parent does: the read returns only when the
    // other end, which only the parent holds, is closed. The thread owns its end
    // and is detached, so that it also watches the exit handlers.
    static void end_with_parent(FileDescriptor parent_lives) {
        std::thread([held = std::move(parent_lives)] {
            std::array<char, 1> byte{};
            static_cast<void>(System::read(held, byte));
            std::_Exit(1);
        }).detach();
    }

    static int broken(const Error & error) {
        std::cerr << "test wrapper: " << error.message() << '\n';
        return 1;
    }
};

}  // namespace luci::testing
