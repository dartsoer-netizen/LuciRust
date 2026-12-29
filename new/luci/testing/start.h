#pragma once

#include <luci/graph/device_kind.h>
#include <luci/testing/case.h>
#include <luci/testing/check.h>
#include <luci/testing/failure.h>
#include <luci/testing/isolation.h>
#include <luci/testing/report.h>

#include <chrono>
#include <cstddef>
#include <cstdlib>
#include <exception>
#include <iostream>
#include <span>
#include <stdexcept>
#include <string>
#include <string_view>
#include <type_traits>
#include <vector>

namespace luci::testing {

// What the command line of a test program names before the optional "gpu".
enum class Takes { nothing, folder, folder_and_fixtures, model_file, case_name };

// Whether the program runs on the GPU when "gpu" follows.
enum class GpuWord { refused, allowed };

// The start of one test program: its command line, its cases, and the end of an
// exception that leaves them.
class Start {
public:
    // Borrows argv, which lives as long as main.
    Start(int argc, const char * const * argv, Takes takes, GpuWord gpu) noexcept
        : arguments_(argv, static_cast<std::size_t>(argc)), takes_(takes), gpu_(gpu) {
        // An exception that cannot leave, as from a noexcept function, still
        // says what it is.
        std::set_terminate([] {
            report(std::current_exception());
            std::abort();
        });
    }

    // This start with another time limit for all the cases together.
    Start within(std::chrono::milliseconds limit) const noexcept {
        Start other = *this;
        other.limit_ = limit;
        return other;
    }

    // Runs the cases in order on what make(*this) returns, in a child process,
    // and ends at the first that fails. A case that makes no expectation fails,
    // and so does a list without cases, and a program that ends in any other
    // way or runs past the limit. The exit code: 0 if all held, 1 if not, 2 if
    // an argument is missing or not understood.
    template <class Make, class Fixture = std::invoke_result_t<Make &, const Start &>>
    int run(Make make, std::vector<Case<Fixture>> cases) const noexcept {
        try {
            if (!accepts_arguments()) {
                return 2;
            }
            return Isolation::run(limit_, [this, &make, &cases](Reporter & reporter) {
                return all_hold(make, cases, reporter);
            });
        } catch (...) {
            report(std::current_exception());
        }
        return 1;
    }

    // Empty unless the program takes the argument.
    std::string folder() const { return argument(1); }
    std::string fixtures() const { return argument(2); }
    std::string model_file() const { return argument(1); }
    std::string case_name() const { return argument(1); }

    DeviceKind device() const {
        // run() lets nothing but "gpu" follow the required arguments.
        return arguments_.size() > required() + 1 ? DeviceKind::gpu : DeviceKind::cpu;
    }

private:
    // Says on stderr what is wrong with the command line, if anything is.
    bool accepts_arguments() const {
        if (arguments_.size() <= required()) {
            std::cerr << usage();
            return false;
        }
        const auto rest = arguments_.subspan(required() + 1);
        if (rest.empty()) {
            return true;
        }
        const bool known = gpu_ == GpuWord::allowed && std::string_view(rest.front()) == "gpu";
        if (!known || rest.size() > 1) {
            std::cerr << "unexpected argument: "
                      << (known ? rest.subspan(1).front() : rest.front()) << '\n';
            return false;
        }
        return true;
    }

    // Whether the fixture and every case did what they should. What did not is
    // written to stderr.
    template <class Make, class Fixture>
    bool all_hold(Make & make, std::vector<Case<Fixture>> & cases,
                  Reporter & reporter) const noexcept {
        try {
            if (cases.empty()) {
                Check::fail("no test case");
            }
            {
                Fixture fixture = make(*this);
                for (Case<Fixture> & one : cases) {
                    require(reporter.case_started(one.name()));
                    run_case(one, fixture);
                }
                require(reporter.cases_ended());
            }
            // A destructor of the fixture may have caught a failure.
            if (Failure::first().empty()) {
                return true;
            }
            std::cerr << Failure::first() << '\n';
        } catch (...) {
            report(std::current_exception());
        }
        return false;
    }

    // A report that cannot be sent ends the run.
    static void require(const Result<void> & told) {
        if (!told) {
            throw std::runtime_error(told.error().message());
        }
    }

    template <class Fixture>
    static void run_case(Case<Fixture> & one, Fixture & fixture) {
        try {
            const std::size_t before = Check::count();
            one.run(fixture);
            if (!Failure::first().empty()) {
                Check::fail("a failed expectation was caught: " + Failure::first());
            }
            if (Check::count() == before) {
                Check::fail("the case made no expectation");
            }
        } catch (...) {
            std::cerr << "case failed: " << one.name() << '\n';
            throw;
        }
    }

    static void report(const std::exception_ptr & thrown) noexcept {
        if (!thrown) {
            return;
        }
        try {
            std::rethrow_exception(thrown);
        } catch (const std::exception & known) {
            std::cerr << known.what() << '\n';
        } catch (...) {
            std::cerr << "unknown exception\n";
        }
    }

    std::size_t required() const noexcept {
        switch (takes_) {
        case Takes::nothing: return 0;
        case Takes::folder:
        case Takes::model_file:
        case Takes::case_name: return 1;
        case Takes::folder_and_fixtures: return 2;
        }
        return 0;
    }
    const char * usage() const noexcept {
        switch (takes_) {
        case Takes::nothing: break;
        case Takes::folder: return "missing argument: folder\n";
        case Takes::folder_and_fixtures: return "missing arguments: folder fixtures\n";
        case Takes::model_file: return "missing argument: model.gguf\n";
        case Takes::case_name: return "missing argument: case\n";
        }
        return "missing argument: program name\n";
    }
    std::string argument(std::size_t at) const {
        return at < arguments_.size() ? std::string(arguments_.subspan(at).front()) : std::string();
    }

    // The CTest TIMEOUT that new/CMakeLists.txt sets.
    static constexpr std::chrono::seconds ctest_timeout{LUCI_TEST_TIMEOUT_SECONDS};
    // What is left of it to end the child and say so before CTest ends both.
    static constexpr std::chrono::seconds report_margin{30};
    static_assert(report_margin < ctest_timeout);

    std::span<const char * const> arguments_;
    Takes takes_;
    GpuWord gpu_;
    std::chrono::milliseconds limit_ = ctest_timeout - report_margin;
};

}  // namespace luci::testing
