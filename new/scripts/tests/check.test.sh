#!/usr/bin/env bash
# Proves that new/scripts/check.sh turns red, and with which exit code. Run it as
# new/scripts/tests/check.test.sh, or through CTest as check_script.
#
# It copies check.sh into a small repository of its own in a new temporary
# folder: cmake, ctest and nm are the real ones, run-clang-tidy, cargo and pgrep
# stand-ins. It needs no GPU and changes nothing of this working tree.
set -euo pipefail

scripts=$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)
work=$(mktemp -d "${TMPDIR:-/tmp}/luci-check-test.XXXXXX")
trap 'rm -rf "$work"' EXIT
work=$(cd "$work" && pwd)
repo=$work/repo
new=$repo/new

# The fixed state of the small repository, from which every case starts.
write_sources() {
    mkdir -p "$new/scripts" "$new/luci/c_api" "$new/luci/graph/tests" "$new/tests" \
        "$new/app" "$repo/.github/ci"
    cp "$scripts/check.sh" "$new/scripts/check.sh"
    cat >"$new/CMakeLists.txt" <<'END'
cmake_minimum_required(VERSION 3.20)
project(small LANGUAGES CXX)
enable_testing()
add_compile_options(-Wall)
add_subdirectory(luci)
add_subdirectory(tests)
END
    cat >"$new/luci/CMakeLists.txt" <<'END'
add_subdirectory(c_api)
add_test(NAME holds COMMAND true)
add_test(NAME app_gpu COMMAND true)
if(NOT GGML_HIP_GRAPHS)
    set_tests_properties(app_gpu PROPERTIES DISABLED ON)
endif()
if(GGML_HIP_GRAPHS)
    add_test(NAME card COMMAND printf "  Device 0: Test Card, gfx0000\n")
endif()
END
    cat >"$new/luci/c_api/CMakeLists.txt" <<'END'
add_library(luci_c_api SHARED luci.cpp)
set_target_properties(luci_c_api PROPERTIES OUTPUT_NAME luci)
END
    echo 'extern "C" int luci_answer() { return 0; }' >"$new/luci/c_api/luci.cpp"
    echo 'add_library(small_test OBJECT two.cpp)' >"$new/tests/CMakeLists.txt"
    echo 'int two() { return 2; }' >"$new/tests/two.cpp"
    echo 'print("checked")' >"$repo/.github/ci/check_new_boundary.py"
    echo 'print("checked")' >"$repo/.github/ci/check_new_tests.py"
}

write_stand_ins() {
    mkdir -p "$work/bin"
    # The four known errors, as the real one prints them, and what a case adds.
    cat >"$work/bin/run-clang-tidy" <<'END'
#!/usr/bin/env bash
for file in $(find luci tests -name '*.cpp'); do
    [ "$file" = "${UNCHECKED:-}" ] || echo "[1/9][0.1s] clang-tidy -p=build $PWD/$file"
done
probes=$PWD/luci/graph/tests
refused="no viable conversion from 'Tensor' to 'const WritableTensor' [clang-diagnostic-error]"
echo "$probes/ggml_header.probe.cpp:2:10: error: 'ggml.h' file not found [clang-diagnostic-error]"
[ -n "${DROP_KNOWN:-}" ] || echo "$probes/weight_write.probe.cpp:13:33: error: $refused"
echo "$probes/weight_write.probe.cpp:16:37: error: $refused"
echo "$probes/weight_write.probe.cpp:19:33: error: no matching conversion for functional-style cast from 'Tensor' to 'luci::WritableTensor' [clang-diagnostic-error]"
[ -z "${FINDING:-}" ] || echo "$PWD/luci/c_api/luci.cpp:1:1: warning: $FINDING [bugprone-stand-in]"
exit 1
END
    cat >"$work/bin/cargo" <<'END'
#!/usr/bin/env bash
[ "$1" != test ] || echo "test result: ok. ${CARGO_PASSED:-3} passed; 0 failed; 1 ignored;"
echo "cargo $1"
END
    printf '#!/usr/bin/env bash\nexit "${PGREP_CODE:-1}"\n' >"$work/bin/pgrep"
    # The real ctest, after which a case can lose or cut the full output.
    cat >"$work/bin/ctest" <<END
#!/usr/bin/env bash
code=0
"$(command -v ctest)" "\$@" || code=\$?
[ -z "\${LOSE_OUTPUT:-}" ] || rm "\$2/Testing/Temporary/LastTest.log"
[ -z "\${CUT_OUTPUT:-}" ] || sed -i '/<end of output>/,\$d' "\$2/Testing/Temporary/LastTest.log"
exit \$code
END
    chmod +x "$work"/bin/*
}

fresh() {
    write_sources
    for probe in ggml_header weight_write; do
        # Not in a target: the stand-in reports their errors.
        echo '// a probe' >"$new/luci/graph/tests/$probe.probe.cpp"
    done
}

configure() {
    cmake -S "$new" -B "$new/build" >"$work/configure.log"
    cmake -S "$new" -B "$new/build-hip" -DGGML_HIP_GRAPHS:BOOL=ON >>"$work/configure.log"
}

wrong=0
# expect <name> <exit code> <start of the last line> [check.sh argument]
expect() {
    local name=$1 code=$2 line=$3 got=0 last
    shift 3
    PATH=$work/bin:$PATH LUCI_CHECK_LOCK=$work/lock \
        "$new/scripts/check.sh" "$@" "$work/logs" >"$work/out" 2>&1 || got=$?
    last=$(tail -n 1 "$work/out")
    if [ "$got" = "$code" ] && [[ $last == "$line"* ]]; then
        echo "ok: $name: exit $got"
    else
        echo "WRONG: $name: exit $got, expected $code and: $line"
        cat "$work/out"
        wrong=1
    fi
    fresh
}

# add_test_to_luci <CMake lines>: more tests than the fixed state has.
add_cmake() {
    printf '%s\n' "$1" >>"$new/luci/CMakeLists.txt"
}

write_stand_ins
fresh
configure
green="NO FAILURE FOUND in"

# because <text>: the output of the last run has to name the reason.
because() {
    if ! grep -qF -- "$1" "$work/out"; then
        echo "WRONG: the reason is not: $1"
        cat "$work/out"
        wrong=1
    fi
}

expect "all steps hold" 0 "$green build ctest_cpu ctest_gpu ctest_gpu_no_graphs"
because "(disabled: app_gpu)"
because "1 on Test Card"
for step in ctest_cpu ctest_gpu ctest_gpu_no_graphs; do
    grep -q '^End testing:' "$work/logs/$step.tests.log" 2>/dev/null || {
        echo "WRONG: no full output of $step"
        wrong=1
    }
done

# Each of these lines alone is an error. No test is allowed to print one.
errors=(
    "an Exception was thrown" "terminate called without an active object"
    "Aborted (core dumped)" "it got SIGSEGV" "Segmentation fault"
    "Traceback (most recent call last):" "check failed: a.cpp:1" "ROCm Error 3"
    "hip: hipErrorOutOfMemory" "ggml_hip: failed to allocate" "  what():  bad"
    "thread 'main' panicked at src/a.rs" "ERROR: LeakSanitizer: detected memory leaks"
    "a.cpp:1:2: runtime error: overflow" "REAL MODEL FAILED: no tokens"
    "a.cpp:1: GGML_ASSERT(x) failed" "CMake Error at a.cmake:1"
)
printf '%s\n' "${errors[@]}" >"$work/errors"
for error in "${errors[@]}"; do
    add_cmake "add_test(NAME bad COMMAND cat $work/error)"
    printf '%s\n' "$error" >"$work/error"
    expect "a passed test that prints: $error" 1 "CHECK FAILED: ctest_cpu, code 1" --cpu
    because "bad: $error"
done

add_cmake 'add_test(NAME bad COMMAND echo "test result: ok. 6 passed; 0 failed")'
expect "a summary of no failure" 0 "$green" --cpu

add_cmake 'if(GGML_HIP_GRAPHS)
    add_test(NAME bad COMMAND echo "an exception on the card")
endif()'
expect "a passed GPU test that prints an exception" 1 "CHECK FAILED: ctest_gpu, code 1"
because "bad: an exception on the card"

LOSE_OUTPUT=1 expect "a missing output" 1 "CHECK FAILED: ctest_cpu, code 1" --cpu
because "no output"
CUT_OUTPUT=1 expect "a cut output" 1 "CHECK FAILED: ctest_cpu, code 1" --cpu
because "incomplete output"

# The child of a test outlives its run. It must not keep the next one out.
add_cmake "add_test(NAME bad COMMAND bash -c \"sleep 120 >/dev/null 2>&1 & echo \$! >$work/left\")"
expect "a test that leaves a child behind" 0 "$green" --cpu
expect "the run after a left-behind child" 0 "$green" --cpu
kill "$(cat "$work/left")"

sed -i '/NAME card /d' "$new/luci/CMakeLists.txt"
expect "no test on the card" 1 "CHECK FAILED: ctest_gpu, code 1"
because "no test started the GPU"
expect "the CPU alone" 0 "$green build ctest_cpu clang_tidy" --cpu
because "the GPU tests"

add_cmake 'add_test(NAME bad COMMAND false)'
expect "a failing test" 8 "CHECK FAILED: ctest_cpu, code 8" --cpu
because "bad (Failed)"

# A core size limit of 1 byte: this abort leaves no dump.
add_cmake 'add_test(NAME bad COMMAND prlimit --core=1:1 bash -c "kill -ABRT $$")'
expect "a test that aborts" 8 "CHECK FAILED: ctest_cpu, code 8" --cpu
because "aborted"

add_cmake 'add_test(NAME bad COMMAND true)
set_tests_properties(bad PROPERTIES DISABLED ON)'
expect "a disabled test, ctest ends with 0" 1 "CHECK FAILED: ctest_cpu, code 1" --cpu
because "1 tests did not pass"

add_cmake 'add_test(NAME bad COMMAND bash -c "exit 77")
set_tests_properties(bad PROPERTIES SKIP_RETURN_CODE 77)'
expect "a skipped test, ctest ends with 0" 1 "CHECK FAILED: ctest_cpu, code 1" --cpu
because "1 tests did not pass"

add_cmake 'set_tests_properties(app_gpu PROPERTIES DISABLED ON)'
expect "app_gpu disabled in the HIP build" 1 "CHECK FAILED: ctest_gpu, code 1"
because "1 tests did not pass"

add_cmake 'if(GGML_HIP_GRAPHS)
    add_test(NAME bad COMMAND bash -c "test -z \"$GGML_CUDA_DISABLE_GRAPHS\"")
endif()'
expect "a test that fails without graphs" 8 "CHECK FAILED: ctest_gpu_no_graphs, code 8"
because "bad (Failed)"

echo 'static void unused() {}' >>"$new/tests/two.cpp"
expect "a compiler warning" 1 "CHECK FAILED: build, code 1" --cpu
because "compiler warnings"
# The object of the warning is there now: it has to be found again.
echo 'static void unused() {}' >>"$new/tests/two.cpp"
cmake --build "$new/build" >"$work/build.log" 2>&1
expect "a warning in a file that is already built" 1 "CHECK FAILED: build, code 1" --cpu
because "compiler warnings"

echo 'not C++' >>"$new/tests/two.cpp"
expect "a build error" 2 "CHECK FAILED: build, code 2" --cpu
because "two.cpp"

mv "$new/build" "$work/build.away"
expect "a missing build directory" 1 "CHECK FAILED: build, code 1" --cpu
because "no build directory"
mv "$work/build.away" "$new/build"

FINDING="something" expect "a clang-tidy finding" 1 "CHECK FAILED: clang_tidy, code 1" --cpu
because "finding: luci/c_api/luci.cpp:1:1: warning: something"
DROP_KNOWN=1 expect "a known clang-tidy error is gone" 1 "CHECK FAILED: clang_tidy, code 1" --cpu
because "missing: luci/graph/tests/weight_write.probe.cpp:13:33"
UNCHECKED=tests/two.cpp expect "a file that clang-tidy left out" 1 \
    "CHECK FAILED: clang_tidy, code 1" --cpu
because "did not check tests/two.cpp"

echo 'import sys; sys.exit(3)' >"$repo/.github/ci/check_new_tests.py"
expect "a CI check" 3 "CHECK FAILED: ci, code 3" --cpu
because "ci: FAILED"
for check in check_new_boundary check_new_tests; do : >"$repo/.github/ci/$check.py"; done
expect "CI checks that print nothing" 1 "CHECK FAILED: ci, code 1" --cpu
because "no output"

CARGO_PASSED=0 expect "cargo without a test" 1 "CHECK FAILED: cargo, code 1" --cpu
because "cargo ran no test"

echo 'extern "C" int other_name() { return 0; }' >>"$new/luci/c_api/luci.cpp"
expect "a foreign exported symbol" 1 "CHECK FAILED: exports, code 1" --cpu
because "exports other symbols"

PGREP_CODE=0 expect "a llama-server process" 1 "CHECK FAILED: ctest_gpu, code 1"
because "a llama-server process runs"

sed -i 's/^GGML_HIP_GRAPHS:BOOL=ON/GGML_HIP_GRAPHS:BOOL=OFF/' "$new/build-hip/CMakeCache.txt"
expect "HIP graphs off" 1 "CHECK FAILED: ctest_gpu, code 1"
because "GGML_HIP_GRAPHS is not ON"

exec 8>"$work/lock"
flock -n 8
expect "a second run" 1 "CHECK FAILED: lock, code 1" --cpu
because "another check.sh runs"
exec 8>&-

expect "an unknown argument" 2 "CHECK FAILED: arguments, code 2" --gpu
because "usage:"

[ "$wrong" = 0 ] || exit 1
echo "check.sh turned red in every case"
