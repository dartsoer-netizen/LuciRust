// An exception inside libluci comes out of the C interface as an Error. CPU
// only: on the GPU the HIP runtime catches bad_alloc and ggml aborts.
#include <luci/c_api/luci.h>

#include <luci/c_api/tests/prompt.h>
#include <luci/testing/check.h>
#include <luci/testing/out_of_memory.h>
#include <luci/testing/start.h>

#include <memory>
#include <string>
#include <vector>

namespace {

using luci::testing::Check;
using luci::testing::OutOfMemory;

void open_returns_the_exception(const std::string & path) {
    using luci::c_api_tests::Prompt;
    luci_engine * engine = nullptr;
    const auto open = [&path, &engine] {
        return std::unique_ptr<luci_error, decltype(&luci_error_free)>(
            luci_engine_open(path.c_str(), Prompt::context, Prompt::chunk, LUCI_DEVICE_CPU,
                             &engine),
            &luci_error_free);
    };

    OutOfMemory::fail_next();
    const auto error = open();
    if (!OutOfMemory::thrown()) {
        Check::fail("no exception was thrown");
    }
    Check::that(error != nullptr && engine == nullptr);
    Check::says(luci_error_message(error.get()), "std::bad_alloc");

    const auto without = open();
    Check::that(without == nullptr && engine != nullptr);
    luci_engine_free(engine);
}

}  // namespace

// Argument: the directory that luci_synthetic_reference wrote.
int main(int argc, char ** argv) {
    using luci::testing::Start;
    const Start start(argc, argv, luci::testing::Takes::folder, luci::testing::GpuWord::refused);
    std::vector<luci::testing::Case<const std::string>> cases{
        {"engine_open", open_returns_the_exception}};
    return start.run(
        [](const Start & arguments) { return arguments.folder() + "/model.gguf"; },
        std::move(cases));
}
