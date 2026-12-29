#pragma once

#include <functional>
#include <string>
#include <utility>

namespace luci::testing {

// One named test case of a program. Fixture is what its cases share.
template <class Fixture>
class Case {
public:
    Case(std::string name, std::function<void(Fixture &)> body)
        : name_(std::move(name)), body_(std::move(body)) {}

    const std::string & name() const { return name_; }
    // Not const: the body changes the fixture, and what it captured.
    void run(Fixture & fixture) { body_(fixture); }

private:
    std::string name_;
    std::function<void(Fixture &)> body_;
};

}  // namespace luci::testing
