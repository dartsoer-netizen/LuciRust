#include <luci/inkling2/loop_schedule.h>
#include <luci/testing/check.h>
#include <luci/testing/element.h>
#include <luci/testing/start.h>

#include <set>
#include <string>

namespace {

using luci::inkling2::LoopRange;
using luci::inkling2::LoopSchedule;
using luci::inkling2::Visit;

class LoopScheduleTest {
public:
    void runs_the_core_three_times() {
        const auto schedule = LoopSchedule::looped(24, LoopRange(6, 18, 3, 64));
        check_.that(schedule && schedule->visits().size() == 48);
        if (!schedule || schedule->visits().size() != 48) {
            return;
        }
        const auto visits = schedule->visits();
        std::set<std::size_t> states;
        for (const Visit & visit : visits) {
            states.insert(visit.state());
        }
        check_.that(states.size() == 48 && *states.rbegin() == 47);
        visits_as(luci::testing::Element::at(visits, 5), 5, 0, 5);
        visits_as(luci::testing::Element::at(visits, 18), 6, 1, 24);
        visits_as(luci::testing::Element::at(visits, 41), 17, 2, 47);
        visits_as(luci::testing::Element::at(visits, 42), 18, 0, 18);
    }

    void makes_one_pass_without_a_loop() {
        const auto schedule = LoopSchedule::single(24);
        check_.that(schedule.visits().size() == 24);
        visits_as(schedule.visits().back(), 23, 0, 23);
    }

    void refuses_a_wrong_loop() {
        for (const LoopRange & loop : {LoopRange(6, 6, 3, 64), LoopRange(18, 6, 3, 64),
                                       LoopRange(6, 25, 3, 64), LoopRange(6, 18, 0, 64)}) {
            const auto schedule = LoopSchedule::looped(24, loop);
            check_.that(!schedule && schedule.error().message().starts_with("wrong loop"));
        }
    }

    int exit_code() const { return check_.exit_code(); }

private:
    void visits_as(const Visit & visit, std::size_t layer, std::size_t pass, std::size_t state) {
        check_.that(visit.layer() == layer && visit.pass() == pass && visit.state() == state);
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
