// The failures of the system calls of the test wrapper, and the calls that a
// signal interrupts. The failures are real ones: a resource limit, a descriptor
// that is not open, a process that is not there.
#include <luci/testing/check.h>
#include <luci/testing/child_process.h>
#include <luci/testing/start.h>
#include <luci/testing/system.h>

#include <pthread.h>
#include <signal.h>  // sysv_signal, pthread_kill
#include <sys/resource.h>
#include <unistd.h>

#include <array>
#include <chrono>
#include <cstddef>
#include <cstdlib>
#include <iostream>
#include <limits>
#include <sstream>
#include <string>
#include <thread>
#include <utility>
#include <vector>

namespace {

using luci::testing::Case;
using luci::testing::Check;
using luci::testing::ChildProcess;
using luci::testing::Ending;
using luci::testing::FileDescriptor;
using luci::testing::Isolation;
using luci::testing::Pipe;
using luci::testing::Reporter;
using luci::testing::Start;
using luci::testing::System;
using luci::testing::Wait;

// A limit of this process, lowered as long as the object lives.
class LoweredLimit {
public:
    using Resource = decltype(RLIMIT_NOFILE);

    LoweredLimit(Resource resource, rlim_t lowered) : resource_(resource) {
        Check::that(::getrlimit(resource_, &before_) == 0);
        rlimit limit = before_;
        limit.rlim_cur = lowered;
        Check::that(::setrlimit(resource_, &limit) == 0);
    }
    LoweredLimit(const LoweredLimit &) = delete;
    LoweredLimit & operator=(const LoweredLimit &) = delete;
    LoweredLimit(LoweredLimit &&) = delete;
    LoweredLimit & operator=(LoweredLimit &&) = delete;
    ~LoweredLimit() { static_cast<void>(::setrlimit(resource_, &before_)); }

private:
    Resource resource_;
    rlimit before_{};
};

// Takes what is written to std::cerr as long as the object lives.
class CapturedErrors {
public:
    CapturedErrors() : before_(std::cerr.rdbuf(text_.rdbuf())) {}
    CapturedErrors(const CapturedErrors &) = delete;
    CapturedErrors & operator=(const CapturedErrors &) = delete;
    CapturedErrors(CapturedErrors &&) = delete;
    CapturedErrors & operator=(CapturedErrors &&) = delete;
    ~CapturedErrors() { std::cerr.rdbuf(before_.rdbuf()); }

    std::string text() const { return text_.str(); }

private:
    std::ostringstream text_;
    // The stream that had the buffer of std::cerr before.
    std::ostream before_;
};

// Interrupts the thread that makes the object with one signal, shortly after,
// and then calls then().
class Interruption {
public:
    template <class Then>
    explicit Interruption(Then then) {
        // Without SA_RESTART, so that the interrupted call returns. The handler
        // is gone after its one delivery.
        Check::that(::sysv_signal(SIGUSR1, [](int) {}) != SIG_ERR);
        sender_ = std::jthread([target = ::pthread_self(), then] {
            std::this_thread::sleep_for(until_blocked);
            static_cast<void>(::pthread_kill(target, SIGUSR1));
            std::this_thread::sleep_for(until_blocked);
            then();
        });
    }

    // Waits for then(). Whether the signal arrived.
    bool delivered() {
        sender_.join();
        return ::sysv_signal(SIGUSR1, SIG_IGN) == SIG_DFL;
    }

private:
    // Long enough for the other thread to be in its call.
    static constexpr std::chrono::milliseconds until_blocked{100};

    std::jthread sender_;
};

class SystemTest {
public:
    void pipe_fails() {
        const LoweredLimit no_files(RLIMIT_NOFILE, 0);
        Check::fails(System::pipe(), "pipe failed: Too many open files");
        wrapper_says("test wrapper: pipe failed: Too many open files\n");
    }

    // The wrapper gets its first pipe, not the second.
    void second_pipe_fails() {
        constexpr int pipe_ends = 2;
        const int lowest_free = FileDescriptor(::dup(STDIN_FILENO)).number();
        Check::that(lowest_free >= 0);
        const LoweredLimit one_pipe(RLIMIT_NOFILE, static_cast<rlim_t>(lowest_free + pipe_ends));
        wrapper_says("test wrapper: pipe failed: Too many open files\n");
    }

    // The limit does not hold for root.
    void fork_fails() {
        const LoweredLimit no_processes(RLIMIT_NPROC, 0);
        Check::fails(System::fork(), "fork failed: Resource temporarily unavailable");
        wrapper_says("test wrapper: fork failed: Resource temporarily unavailable\n");
    }

    // poll refuses more descriptors than the process may have.
    void poll_fails() {
        const LoweredLimit no_files(RLIMIT_NOFILE, 0);
        Check::fails(System::readable(FileDescriptor(), std::chrono::milliseconds(0)),
                     "poll failed: Invalid argument");
    }

    void read_and_write_fail() {
        std::array<char, 1> byte{};
        Check::fails(System::read(FileDescriptor(), byte), "read failed: Bad file descriptor");
        Check::fails(System::write(FileDescriptor(), "x"), "write failed: Bad file descriptor");
    }

    void wait_and_kill_fail() {
        // No child of this process.
        Check::fails(System::wait(::getpid(), Wait::only_look), "wait failed: No child processes");
        // Above every process id that the kernel gives.
        Check::fails(System::kill(std::numeric_limits<pid_t>::max()),
                     "kill failed: No such process");
    }

    void read_is_repeated() {
        Pipe pipe = Check::value(System::pipe());
        const FileDescriptor in = pipe.take_in();
        const FileDescriptor out = pipe.take_out();
        Interruption interruption([&out] { static_cast<void>(System::write(out, "x")); });
        std::array<char, 1> byte{};
        Check::that(Check::value(System::read(in, byte)) == byte.size());
        Check::that(interruption.delivered());
    }

    void write_is_repeated() {
        Pipe pipe = Check::value(System::pipe());
        const FileDescriptor in = pipe.take_in();
        const FileDescriptor out = pipe.take_out();
        Check::succeeds(System::write(out, std::string(pipe_bytes, 'a')));
        // The pipe is full: the next write blocks until this has emptied it.
        Interruption interruption([&in] {
            std::array<char, pipe_bytes> bytes{};
            static_cast<void>(System::read(in, bytes));
        });
        Check::succeeds(System::write(out, "b"));
        Check::that(interruption.delivered());
    }

    // A ChildProcess that goes ends its child and leaves no zombie: a child that
    // still ran or had not been waited for could be looked at.
    void child_is_ended() {
        // Long enough to outlast the test, and ends by itself if nobody ends it.
        constexpr std::chrono::seconds child_lifetime{5};
        const pid_t child = Check::value(System::fork());
        if (child == 0) {
            std::this_thread::sleep_for(child_lifetime);
            std::_Exit(EXIT_SUCCESS);
        }
        {
            const ChildProcess owner(child);
        }
        Check::fails(System::wait(child, Wait::only_look), "wait failed: No child processes");
    }

    void wait_is_repeated() {
        constexpr std::chrono::milliseconds child_runs{300};
        const pid_t child = Check::value(System::fork());
        if (child == 0) {
            std::this_thread::sleep_for(child_runs);
            std::_Exit(EXIT_SUCCESS);
        }
        Interruption interruption([] {});
        const Ending ending = Check::value(Check::value(System::wait(child, Wait::until_ended)));
        Check::that(ending.exited_with(EXIT_SUCCESS));
        Check::that(interruption.delivered());
    }

    // An interrupted poll is no failure: its caller looks again.
    void poll_is_interrupted() {
        constexpr std::chrono::seconds longer_than_the_signal{10};
        Pipe pipe = Check::value(System::pipe());
        const FileDescriptor in = pipe.take_in();
        const FileDescriptor out = pipe.take_out();
        Interruption interruption([] {});
        Check::that(!Check::value(System::readable(in, longer_than_the_signal)));
        Check::that(interruption.delivered());
    }

    void core_dump_is_named() {
        // The bit of a wait status that says that the kernel dumped core.
        constexpr int dumped = 0x80;
        Check::says(Ending(SIGSEGV).cause(), "killed by SIGSEGV");
        Check::says(Ending(SIGSEGV | dumped).cause(), "killed by SIGSEGV (core dumped)");
    }

private:
    // The default size of a pipe.
    static constexpr std::size_t pipe_bytes = 65536;

    // Isolation::run fails with this, and does not run the test.
    static void wrapper_says(const std::string & message) {
        constexpr std::chrono::seconds limit{1};
        const CapturedErrors errors;
        const int code = Isolation::run(limit, [](Reporter &) { return true; });
        Check::that(code == 1);
        Check::says(errors.text(), message);
    }
};

}  // namespace

int main(int argc, char ** argv) {
    const Start start(argc, argv, luci::testing::Takes::nothing, luci::testing::GpuWord::refused);
    std::vector<Case<SystemTest>> cases{
        {"pipe_fails", &SystemTest::pipe_fails},
        {"second_pipe_fails", &SystemTest::second_pipe_fails},
        {"poll_fails", &SystemTest::poll_fails},
        {"read_and_write_fail", &SystemTest::read_and_write_fail},
        {"wait_and_kill_fail", &SystemTest::wait_and_kill_fail},
        {"read_is_repeated", &SystemTest::read_is_repeated},
        {"write_is_repeated", &SystemTest::write_is_repeated},
        {"wait_is_repeated", &SystemTest::wait_is_repeated},
        {"child_is_ended", &SystemTest::child_is_ended},
        {"poll_is_interrupted", &SystemTest::poll_is_interrupted},
        {"core_dump_is_named", &SystemTest::core_dump_is_named},
    };
    if (::geteuid() != 0) {
        cases.emplace_back("fork_fails", &SystemTest::fork_fails);
    } else {
        std::cout << "fork_fails is left out: the limit does not hold for root\n";
    }
    return start.run([](const Start &) { return SystemTest(); }, std::move(cases));
}
