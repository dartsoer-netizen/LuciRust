#include <luci/inkling2/loop_schedule.h>
#include <luci/testing/check.h>
#include <luci/testing/element.h>
#include <luci/testing/start.h>

#include <array>
#include <set>
#include <string>

namespace {

using luci::inkling2::LoopRange;
using luci::inkling2::LoopSchedule;
using luci::inkling2::Visit;

constexpr std::size_t layers = 24;

// What one visit of a schedule is expected to be.
class Expected {
public:
    constexpr Expected(std::size_t index, std::size_t layer, std::size_t pass, std::size_t state)
        : index_(index), layer_(layer), pass_(pass), state_(state) {}

    constexpr std::size_t index() const { return index_; }
    constexpr std::size_t layer() const { return layer_; }
    constexpr std::size_t pass() const { return pass_; }
    constexpr std::size_t state() const { return state_; }

private:
    std::size_t index_;
    std::size_t layer_;
    std::size_t pass_;
    std::size_t state_;
};

class LoopScheduleTest {
public:
    void runs_the_core_three_times() {
        constexpr std::size_t looped_visits = 48;
        constexpr std::size_t last_state = 47;
        const auto schedule = LoopSchedule::looped(layers, LoopRange(6, 18, 3, 64));
        check_.that(schedule && schedule->visits().size() == looped_visits);
        if (!schedule || schedule->visits().size() != looped_visits) {
            return;
        }
        const auto visits = schedule->visits();
        std::set<std::size_t> states;
        for (const Visit & visit : visits) {
            states.insert(visit.state());
        }
        check_.that(states.size() == looped_visits && *states.rbegin() == last_state);
        // Index, layer, pass, state.
        constexpr std::array rows{Expected(5, 5, 0, 5), Expected(18, 6, 1, 24),
                                  Expected(41, 17, 2, 47), Expected(42, 18, 0, 18)};
        for (const Expected & row : rows) {
            visits_as(luci::testing::Element::at(visits, row.index()), row);
        }
    }

    void makes_one_pass_without_a_loop() {
        const auto schedule = LoopSchedule::single(layers);
        check_.that(schedule.visits().size() == layers);
        constexpr Expected last(23, 23, 0, 23);
        visits_as(schedule.visits().back(), last);
    }

    void refuses_a_wrong_loop() {
        for (const LoopRange & loop : {LoopRange(6, 6, 3, 64), LoopRange(18, 6, 3, 64),
                                       LoopRange(6, 25, 3, 64), LoopRange(6, 18, 0, 64)}) {
            const auto schedule = LoopSchedule::looped(layers, loop);
            check_.that(!schedule && schedule.error().message().starts_with("wrong loop"));
        }
    }

    int exit_code() const { return check_.exit_code(); }

private:
    void visits_as(const Visit & visit, const Expected & expected) {
        check_.that(visit.layer() == expected.layer() && visit.pass() == expected.pass() &&
                    visit.state() == expected.state());
    }

    luci::testing::Check check_;
};

}  // namespace

int main(int argc, char ** argv) {
    using luci::testing::Start;
    return Start(argc, argv, luci::testing::Takes::nothing, luci::testing::GpuWord::refused)
        .run([](const Start &) {
        LoopScheduleTest test;
        test.runs_the_core_three_times();
        test.makes_one_pass_without_a_loop();
        test.refuses_a_wrong_loop();
        return test.exit_code();
    });
}
