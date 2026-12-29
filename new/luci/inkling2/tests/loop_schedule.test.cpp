#include <luci/inkling2/loop_schedule.h>
#include <luci/testing/check.h>
#include <luci/testing/element.h>
#include <luci/testing/start.h>

#include <array>
#include <set>
#include <string_view>
#include <utility>
#include <string>

using luci::testing::Check;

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
        const LoopSchedule schedule =
            Check::value(LoopSchedule::looped(layers, LoopRange(6, 18, 3, 64)));
        Check::that(schedule.visits().size() == looped_visits);
        const auto visits = schedule.visits();
        std::set<std::size_t> states;
        for (const Visit & visit : visits) {
            states.insert(visit.state());
        }
        Check::that(states.size() == looped_visits && *states.rbegin() == last_state);
        // Index, layer, pass, state.
        constexpr std::array rows{Expected(5, 5, 0, 5), Expected(18, 6, 1, 24),
                                  Expected(41, 17, 2, 47), Expected(42, 18, 0, 18)};
        for (const Expected & row : rows) {
            visits_as(luci::testing::Element::at(visits, row.index()), row);
        }
    }

    void makes_one_pass_without_a_loop() {
        const auto schedule = LoopSchedule::single(layers);
        Check::that(schedule.visits().size() == layers);
        constexpr Expected last(23, 23, 0, 23);
        visits_as(schedule.visits().back(), last);
    }

    void refuses_a_wrong_loop() {
        const auto wrong = std::to_array<std::pair<LoopRange, std::string_view>>({
            {LoopRange(6, 6, 3, 64), "wrong loop: layers 6 to 6 of 24, 3 passes"},
            {LoopRange(18, 6, 3, 64), "wrong loop: layers 18 to 6 of 24, 3 passes"},
            {LoopRange(6, 25, 3, 64), "wrong loop: layers 6 to 25 of 24, 3 passes"},
            {LoopRange(6, 18, 0, 64), "wrong loop: layers 6 to 18 of 24, 0 passes"},
        });
        for (const auto & [loop, message] : wrong) {
            Check::fails(LoopSchedule::looped(layers, loop), message);
        }
    }

private:
    void visits_as(const Visit & visit, const Expected & expected) {
        Check::that(visit.layer() == expected.layer() && visit.pass() == expected.pass() &&
                    visit.state() == expected.state());
    }

};

}  // namespace

int main(int argc, char ** argv) {
    using luci::testing::Start;
    const Start start(argc, argv, luci::testing::Takes::nothing, luci::testing::GpuWord::refused);
    return start.run(
        [](const Start &) { return LoopScheduleTest(); },
        {
            {"runs_the_core_three_times", &LoopScheduleTest::runs_the_core_three_times},
            {"makes_one_pass_without_a_loop", &LoopScheduleTest::makes_one_pass_without_a_loop},
            {"refuses_a_wrong_loop", &LoopScheduleTest::refuses_a_wrong_loop},
        });
}
