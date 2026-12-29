// One case per run, named by the argument. expect_failure.cmake runs each wrong
// case in its own process, as a failed expectation marks the process.
#include <luci/testing/check.h>
#include <luci/testing/start.h>

#include <sys/resource.h>
#include <unistd.h>

#include <algorithm>
#include <atomic>
#include <chrono>
#include <csignal>
#include <cstdlib>
#include <exception>
#include <iostream>
#include <map>
#include <optional>
#include <source_location>
#include <stdexcept>
#include <string>
#include <string_view>
#include <thread>
#include <utility>
#include <vector>

namespace {

using luci::Error;
using luci::Result;
using luci::testing::Case;
using luci::testing::Check;
using luci::testing::Start;

constexpr int held_value = 7;
constexpr std::chrono::hours longer_than_any_limit{1};
// With this core size limit the kernel starts no dump, also not through the pipe
// of systemd-coredump, which it does with a limit of 0.
constexpr rlim_t core_limit_without_dump = 1;
// The limit of the case that hangs, short so that the test is quick.
constexpr std::chrono::milliseconds hang_limit{1000};

// A wrong case names its line, which the failure has to name too: it calls
// place() on the line of the wrapper it tests.
class CheckTest {
public:
    // Made in main, before the process of the cases.
    CheckTest() = default;
    explicit CheckTest(rlim_t core_limit) noexcept : core_limit_(core_limit) {}

    // The soft core size limit of this process.
    static rlim_t core_limit() {
        rlimit limit{};
        Check::that(::getrlimit(RLIMIT_CORE, &limit) == 0);
        return limit.rlim_cur;
    }

    void holds() {
        // The wrapper leaves the dump of a crash as the caller of the test set it.
        Check::that(core_limit() == core_limit_);
        Check::that(true);
        Check::that(Check::value(Result<int>(held_value)) == held_value);
        Check::that(Check::value(std::optional<int>(held_value)) == held_value);
        int object = held_value;
        Check::that(&Check::value(&object) == &object);
        Check::succeeds(Result<void>());
        Check::succeeds(Result<int>(held_value));
        Check::says("broken", "broken");
        Check::fails(Result<int>(Error("broken")), "broken");
        Check::fails(Result<void>(Error("broken")), "broken");
    }

    // clang-format off
    void that() { place(); Check::that(false); went_on(); }
    void fail() { place(); Check::fail("given"); }
    void value_of_a_result() { place(); Check::value(Result<int>(Error("broken"))); went_on(); }
    void value_of_a_pointer() { place(); Check::value(static_cast<int *>(nullptr)); went_on(); }
    void value_of_an_optional() { place(); Check::value(std::optional<int>()); went_on(); }
    void succeeds() { place(); Check::succeeds(Result<void>(Error("broken"))); went_on(); }
    void succeeds_with_a_value() { place(); Check::succeeds(Result<int>(Error("broken"))); went_on(); }
    void says() { place(); Check::says("other", "one"); went_on(); }
    void says_nothing() { place(); Check::says("other", ""); went_on(); }
    void fails_on_a_value() { place(); Check::fails(Result<int>(held_value), "broken"); went_on(); }
    void fails_on_success() { place(); Check::fails(Result<void>(), "broken"); went_on(); }
    void fails_with_another_text() { place(); Check::fails(Result<int>(Error("bent")), "broken"); went_on(); }
    void fails_without_a_text() { place(); Check::fails(Result<void>(Error("bent")), ""); went_on(); }
    void swallowed() {
        try {
            place(); Check::that(false);
        } catch (const luci::testing::Failure &) {
            std::cout << "caught\n";
        }
    }
    // No exception can leave the body of a thread, as none can leave a noexcept
    // function: the failure ends the process where it is.
    void on_another_thread() {
        leave_no_core_dump();
        const auto at = std::source_location::current(); place(at);
        std::thread([at] { Check::that(false, at); }).join();
        went_on();
    }
    // clang-format on
    void without_an_expectation() {}
    // Raised this way, as a throw expression of an int is not allowed.
    void unknown_exception() { std::rethrow_exception(std::make_exception_ptr(held_value)); }
    void next() {
        went_on();
        Check::that(true);
    }

    // The ways to end a test that no handler of exceptions sees.
    // clang-format off
    void aborts() { leave_no_core_dump(); std::abort(); }
    void segfaults() { leave_no_core_dump(); raise(SIGSEGV); }
    void float_error() { leave_no_core_dump(); raise(SIGFPE); }
    void is_killed() { raise(SIGKILL); }
    void exits_with_success() { std::exit(EXIT_SUCCESS); }
    // clang-format on
    void standard_exception() {
        std::rethrow_exception(std::make_exception_ptr(std::runtime_error("thrown by a case")));
    }
    void throw_in_destructor() {
        leave_no_core_dump();
        const ThrowsAtEnd object;
        Check::that(true);
    }
    // Every case holds, and the program still does not end well.
    void abort_at_exit() {
        leave_no_core_dump();
        Check::that(true);
        Check::that(std::atexit([] { std::abort(); }) == 0);
    }
    void hangs() { std::this_thread::sleep_for(longer_than_any_limit); }
    void parent_is_killed() {
        Check::that(::kill(::getppid(), SIGKILL) == 0);
        std::this_thread::sleep_for(longer_than_any_limit);
    }
    void parent_is_killed_while_busy() {
        Check::that(::kill(::getppid(), SIGKILL) == 0);
        const std::atomic<bool> stopped{false};
        while (!stopped.load()) {
        }
    }
    void holds_quietly() { Check::that(true); }

private:
    class ThrowsAtEnd {
    public:
        ThrowsAtEnd() = default;
        ThrowsAtEnd(const ThrowsAtEnd &) = delete;
        ThrowsAtEnd & operator=(const ThrowsAtEnd &) = delete;
        ThrowsAtEnd(ThrowsAtEnd &&) = delete;
        ThrowsAtEnd & operator=(ThrowsAtEnd &&) = delete;
        ~ThrowsAtEnd() {
            std::rethrow_exception(
                std::make_exception_ptr(std::runtime_error("thrown by a destructor")));
        }
    };

    // For the cases that end with a signal on purpose, and only for them: a
    // crash of any other case keeps its dump. A hard limit of 0 stays.
    static void leave_no_core_dump() {
        rlimit limit{};
        Check::that(::getrlimit(RLIMIT_CORE, &limit) == 0);
        limit.rlim_cur = std::min(core_limit_without_dump, limit.rlim_max);
        Check::that(::setrlimit(RLIMIT_CORE, &limit) == 0);
    }

    static void raise(int signal) { Check::that(std::raise(signal) == 0); }

    static void place(std::source_location at = std::source_location::current()) {
        // Flushed: a case that aborts loses what is buffered.
        std::cout << "expected at " << at.file_name() << ':' << at.line() << '\n' << std::flush;
    }
    static void went_on() { std::cout << "went on\n" << std::flush; }

    rlim_t core_limit_ = 0;
};

}  // namespace

int main(int argc, char ** argv) {
    const Start start(argc, argv, luci::testing::Takes::case_name, luci::testing::GpuWord::refused);
    const std::map<std::string_view, void (CheckTest::*)()> all{
        {"holds", &CheckTest::holds},
        {"that", &CheckTest::that},
        {"fail", &CheckTest::fail},
        {"value_of_a_result", &CheckTest::value_of_a_result},
        {"value_of_a_pointer", &CheckTest::value_of_a_pointer},
        {"value_of_an_optional", &CheckTest::value_of_an_optional},
        {"succeeds", &CheckTest::succeeds},
        {"succeeds_with_a_value", &CheckTest::succeeds_with_a_value},
        {"says", &CheckTest::says},
        {"says_nothing", &CheckTest::says_nothing},
        {"fails_on_a_value", &CheckTest::fails_on_a_value},
        {"fails_on_success", &CheckTest::fails_on_success},
        {"fails_with_another_text", &CheckTest::fails_with_another_text},
        {"fails_without_a_text", &CheckTest::fails_without_a_text},
        {"swallowed", &CheckTest::swallowed},
        {"on_another_thread", &CheckTest::on_another_thread},
        {"without_an_expectation", &CheckTest::without_an_expectation},
        {"unknown_exception", &CheckTest::unknown_exception},
        {"standard_exception", &CheckTest::standard_exception},
        {"aborts", &CheckTest::aborts},
        {"segfaults", &CheckTest::segfaults},
        {"float_error", &CheckTest::float_error},
        {"is_killed", &CheckTest::is_killed},
        {"exits_with_success", &CheckTest::exits_with_success},
        {"throw_in_destructor", &CheckTest::throw_in_destructor},
        {"abort_at_exit", &CheckTest::abort_at_exit},
        {"hangs", &CheckTest::hangs},
        {"parent_is_killed", &CheckTest::parent_is_killed},
        {"parent_is_killed_while_busy", &CheckTest::parent_is_killed_while_busy},
    };
    // Each wrong case is followed by another, which must not run. A name that
    // is not known leaves the list empty.
    std::vector<Case<CheckTest>> cases;
    const std::string name = start.case_name();
    if (const auto found = all.find(name); found != all.end()) {
        cases.emplace_back(name, found->second);
        if (name != "holds" && name != "abort_at_exit") {
            cases.emplace_back("next", &CheckTest::next);
        }
    } else if (name == "abort_in_the_second") {
        cases.emplace_back("first", &CheckTest::holds_quietly);
        cases.emplace_back("second", &CheckTest::aborts);
    }
    const Start chosen = name == "hangs" ? start.within(hang_limit) : start;
    rlimit core{};
    if (::getrlimit(RLIMIT_CORE, &core) != 0) {
        return 1;
    }
    return chosen.run([core](const Start &) { return CheckTest(core.rlim_cur); },
                      std::move(cases));
}
