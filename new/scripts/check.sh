#!/usr/bin/env bash
# The one command that checks new/. Its exit code is the verdict.
#
#   new/scripts/check.sh [--cpu] [log directory]
#
# new/build and, without --cpu, new/build-hip have to be configured. Each step
# prints one line, the first failed step ends the run. --cpu leaves out the
# steps of the HIP build. The logs go to the given directory, by default to a new
# one. Only one run at a time: LUCI_CHECK_LOCK names the lock file, which only
# the test of this script changes, new/scripts/tests/check.test.sh.
#
# A ctest step leaves the whole output of every test in <step>.tests.log and
# fails on any error in it, also when the test passed.
set -euo pipefail
shopt -s inherit_errexit

root=$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)
readonly root

# The only test that may not run, and only in the CPU build: without a GPU,
# app_gpu, the GPU tests of new/app, is a disabled entry (app/CMakeLists.txt).
readonly cpu_disabled_test=app_gpu

# What clang-tidy has to find, no more and no less: the probes are files that
# must not compile.
readonly probes=luci/graph/tests
known_findings() {
    local refused="no viable conversion from 'Tensor' to 'const WritableTensor'"
    printf '%s\n' \
        "$probes/ggml_header.probe.cpp:2:10: error: 'ggml.h' file not found" \
        "$probes/weight_write.probe.cpp:13:33: error: $refused" \
        "$probes/weight_write.probe.cpp:16:37: error: $refused" \
        "$probes/weight_write.probe.cpp:19:33: error: no matching conversion for functional-style cast from 'Tensor' to 'luci::WritableTensor'"
}

cpu_only=0
logs=""
for argument in "$@"; do
    case $argument in
        --cpu) cpu_only=1 ;;
        -*)
            echo "usage: check.sh [--cpu] [log directory]"
            echo "CHECK FAILED: arguments, code 2"
            exit 2
            ;;
        *) logs=$argument ;;
    esac
done
[ -n "$logs" ] || logs=$(mktemp -d "${TMPDIR:-/tmp}/luci-check.XXXXXX")
mkdir -p "$logs"
logs=$(cd "$logs" && pwd)

exec 9>"${LUCI_CHECK_LOCK:-/tmp/luci-check.lock}"
if ! flock -n 9; then
    echo "another check.sh runs"
    echo "CHECK FAILED: lock, code 1"
    exit 1
fi

# Half of the cores.
jobs=$(($(nproc) / 2))
[ "$jobs" -gt 0 ] || jobs=1
readonly jobs tests_at_once=4
export HIP_VISIBLE_DEVICES=${HIP_VISIBLE_DEVICES:-0}

# A step runs in a subshell with these: it writes to $log, leaves the number of
# what it checked in $logs/$step.count, and ends with a code that is not 0 if it
# failed.
die() {
    printf 'check.sh: %s\n' "$*" >>"$log"
    exit 1
}

require_output() {
    [ -s "$1" ] || die "no output: $1"
}

# Builds $1 and compiles every file of new/ again, so that no warning is hidden
# in an object of an earlier build. Adds the number of compiled files to $2.
build_one() {
    local build=$1 output=$logs/build_${1##*/}.log folder warnings compiled
    [ -f "$build/CMakeCache.txt" ] || die "no build directory: $build"
    for folder in "$build/luci" "$build/tests"; do
        [ ! -d "$folder" ] || find "$folder" -name '*.o' -delete
    done
    local code=0
    cmake --build "$build" -j "$jobs" >"$output" 2>&1 || code=$?
    cat "$output" >>"$log"
    [ "$code" = 0 ] || exit "$code"
    require_output "$output"
    warnings=$(awk -v new="$root/new" \
        '(index($0, new "/luci/") == 1 || index($0, new "/tests/") == 1) && /warning:/' "$output")
    [ -z "$warnings" ] || die "compiler warnings in $build"
    compiled=$(find "$build" -name '*.o' \( -path "$build/luci/*" -o -path "$build/tests/*" \) |
        awk 'END { print NR }')
    [ "$compiled" -gt 0 ] || die "no file of new/ was compiled in $build"
    echo $(($2 + compiled))
}

step_build() {
    local count
    count=$(build_one "$root/new/build" 0)
    [ "$cpu_only" = 1 ] || count=$(build_one "$root/new/build-hip" "$count")
    echo "$count files" >"$logs/build.count"
}

# What the output of a passed test must not hold, in any case of letters, unless
# $expected_errors lists the line for this test, which holds the errors that a
# test causes on purpose. Without that file no line is expected.
readonly expected_errors=$root/new/scripts/expected_errors.txt
readonly signals='sig(abrt|segv|bus|fpe|ill|kill|term|trap)|segmentation fault|core dumped|abort'
readonly reports='traceback|panicked|what[(][)]|leak|sanitizer|assert|terminate called'
readonly failures='error|exception|check failed|failed:|failed to|[1-9][0-9]* (tests? )?failed'
readonly error_text="$signals|$reports|$failures"

# scan_output <full output> <passed tests> <cpu or gpu> <build> <its test list>
# Fails on an incomplete output and on lines of errors that are not the expected
# ones. For the GPU it adds to $note how many tests name the card that they
# started.
scan_output() {
    require_output "$1"
    local result whole errors cards ended
    result=$(awk -v errors="$error_text" -v log_file="$log" -v device="$3" \
        -v build="$4" -v root="$root" -v expected_file="$expected_errors" \
        -v test_list="$5" '
        function replace(text, old, new,    at, done) {
            while ((at = index(text, old))) {
                done = done substr(text, 1, at - 1) new
                text = substr(text, at + length(old))
            }
            return done text
        }
        # What differs between two runs or builds, for both sides.
        function normal(text) {
            text = replace(replace(text, build, "<build>"), root, "<root>")
            gsub(/[0-9a-f]{16} t /, "<address> t ", text)
            gsub(/build\.make:[0-9]+:/, "build.make:<line>:", text)
            gsub(/Makefile2:[0-9]+:/, "Makefile2:<line>:", text)
            gsub(/Makefile:[0-9]+:/, "Makefile:<line>:", text)
            return text
        }
        function problem(test, text) { found[++f] = "check.sh: " test ": " text }
        BEGIN {
            while ((getline entry < test_list) > 0)
                if (split(entry, word, " ") == 3 && word[1] == "Test") known[word[3]] = 1
            while ((getline entry < expected_file) > 0) {
                if (entry == "" || entry ~ /^#/) continue
                if (entry !~ /^[^\t]+\t[1-9][0-9]*\t(any|gpu)\t./) {
                    problem("expected_errors.txt", "not an entry: " entry)
                    continue
                }
                split(entry, column, "\t")
                if (column[3] == "gpu" && device != "gpu") continue
                text = entry
                sub(/^[^\t]+\t[0-9]+\t[a-z]+\t/, "", text)
                key = column[1] SUBSEP normal(text)
                if (key in times) problem(column[1], "listed twice: " text)
                else listed[++l] = key
                times[key] = column[2]
                if (!(column[1] in known))
                    problem(column[1], "listed, but no build has this test: " text)
            }
        }
        inside && /^<end of output>$/ { inside = 0; complete = 1; next }
        inside {
            if (tolower($0) ~ errors) {
                key = name SUBSEP normal($0)
                got[key]++
                line_name[++e] = name
                line_key[e] = key
                line_text[e] = $0
            }
            if (match($0, /^ *Device [0-9]+: [^,]+, gfx/)) {
                card = substr($0, RSTART, RLENGTH - length(", gfx"))
                sub(/^ *Device [0-9]+: /, "", card)
                if (!counted[card, name]++) on[card]++
            }
            next
        }
        head { head = 0; inside = 1; next }
        /^Output:$/ { head = 1; next }
        /^[0-9]+\/[0-9]+ Testing: / { name = $3; complete = 0; disabled = 0; next }
        # ctest writes a disabled test as passed, with no command.
        /^Command: ""$/ { disabled = 1 }
        complete && /^Test (Passed\.|Pass Reason:)$/ {
            if (!disabled) { whole++; ran[name] = 1 }
            complete = 0
        }
        /^End testing:/ { ended = 1 }
        END {
            for (i = 1; i <= e; i++) {
                if (line_key[i] in times) continue
                if (!(line_name[i] in bad)) {
                    bad[line_name[i]] = 1
                    names = names " " line_name[i]
                }
                problem(line_name[i], line_text[i])
            }
            for (i = 1; i <= l; i++) {
                key = listed[i]
                split(key, part, SUBSEP)
                if (!(part[1] in ran)) continue
                if (!(key in got)) problem(part[1], "missing: " part[2])
                else if (got[key] != times[key])
                    problem(part[1], got[key] " times, listed " times[key] ": " part[2])
            }
            if (names != "") print "check.sh: passed tests with errors:" names >>log_file
            for (i = 1; i <= f; i++) print found[i] >>log_file
            for (card in on) cards = cards ", " on[card] " on " card
            print whole + 0; print f + 0; print ended + 0; print cards
        }' "$1")
    { read -r whole && read -r errors && read -r ended && read -r cards || true; } <<<"$result"
    [ "$ended" = 1 ] && [ "$whole" = "$2" ] ||
        die "incomplete output: $whole of $2 passed tests in $1"
    [ "$errors" = 0 ] || die "$errors problems with errors in passed tests, all in $log"
    [ "$3" = cpu ] || {
        [ -n "$cards" ] || die "no test started the GPU"
        note+=$cards
    }
}

# run_tests <build> <tests at once> <test that may be disabled, or empty> <cpu or gpu>
# $log gets what ctest says, $logs/$step.tests.log the whole output of every test.
run_tests() {
    local last=$1/Testing/Temporary/LastTest.log output=$logs/$step.tests.log code=0
    local tests=$logs/$step.tests.list
    ctest --test-dir "$1" -N >"$tests" 2>&1 || die "ctest cannot list the tests of $1"
    rm -f "$last" "$output"
    ctest --test-dir "$1" -j "$2" --no-tests=error --stop-on-failure --output-on-failure \
        >"$log" 2>&1 || code=$?
    [ ! -f "$last" ] || cp "$last" "$output"
    [ "$code" = 0 ] || exit "$code"
    require_output "$log"
    local result
    result=$(awk -v allowed="$3" '
        /^ *[0-9]+\/[0-9]+ Test +#[0-9]+: / {
            if (/ Passed +[0-9.]+ sec *$/) passed++
            else if ($4 == allowed && /\*\*\*Not Run \(Disabled\)/) disabled++
            else wrong++
        }
        END { print passed + 0, disabled + 0, wrong + 0 }' "$log")
    local passed disabled wrong
    read -r passed disabled wrong <<<"$result"
    [ "$wrong" = 0 ] || die "$wrong tests did not pass, though ctest ended with 0"
    [ "$passed" -gt 0 ] || die "no test passed"
    local note=""
    [ "$disabled" = 0 ] || note=" (disabled: $3)"
    scan_output "$output" "$passed" "$4" "$1" "$tests"
    echo "$passed tests$note" >"$logs/$step.count"
}

step_ctest_cpu() {
    run_tests "$root/new/build" "$tests_at_once" "$cpu_disabled_test" cpu
}

# The tests that start the card run one after another, they share its memory:
# CMake gives each of them the RESOURCE_LOCK gpu. The other tests run beside them.
require_gpu() {
    grep -qx 'GGML_HIP_GRAPHS:BOOL=ON' "$root/new/build-hip/CMakeCache.txt" ||
        die "GGML_HIP_GRAPHS is not ON in new/build-hip"
    local found=0
    pgrep -x llama-server >/dev/null || found=$?
    [ "$found" != 0 ] || die "a llama-server process runs, it holds the GPU"
    [ "$found" = 1 ] || die "pgrep ended with $found"
}

step_ctest_gpu() {
    require_gpu
    unset GGML_CUDA_DISABLE_GRAPHS
    run_tests "$root/new/build-hip" "$tests_at_once" "" gpu
}

step_ctest_gpu_no_graphs() {
    require_gpu
    export GGML_CUDA_DISABLE_GRAPHS=1
    run_tests "$root/new/build-hip" "$tests_at_once" "" gpu
}

step_clang_tidy() {
    cd "$root/new"
    local code=0
    run-clang-tidy -p build -j "$jobs" -quiet '^.*/new/(luci|tests)/.*\.cpp$' >"$log" 2>&1 ||
        code=$?
    # 1 is its code for the known errors.
    [ "$code" -le 1 ] || exit "$code"
    require_output "$log"
    ! grep -qE 'Stack dump|PLEASE submit a bug report|terminated by signal' "$log" ||
        die "clang-tidy crashed"
    local file files=0
    while IFS= read -r file; do
        awk -v file=" $root/new/$file" \
            '/^\[/ && substr($0, length($0) - length(file) + 1) == file { seen = 1 }
             END { exit !seen }' "$log" || die "clang-tidy did not check $file"
        files=$((files + 1))
    done < <(find luci tests -name '*.cpp' | sort)
    [ "$files" -gt 0 ] || die "clang-tidy had no file"
    awk -v new="$root/new/" '/(warning|error): / {
            if (index($0, new) == 1) $0 = substr($0, length(new) + 1)
            sub(/ \[[^][]*\]$/, "")
            print
        }' "$log" | LC_ALL=C sort -u >"$logs/clang_tidy.findings"
    known_findings | LC_ALL=C sort >"$logs/clang_tidy.known"
    if ! diff "$logs/clang_tidy.known" "$logs/clang_tidy.findings" >"$logs/clang_tidy.diff"; then
        sed -n 's/^< /check.sh: missing: /p; s/^> /check.sh: finding: /p' "$logs/clang_tidy.diff" >>"$log"
        die "clang-tidy did not find exactly the known errors"
    fi
    echo "$files files" >"$logs/$step.count"
}

step_ci() {
    local files
    python3 "$root/.github/ci/check_new_boundary.py" >"$log" 2>&1
    python3 "$root/.github/ci/check_new_tests.py" >>"$log" 2>&1
    require_output "$log"
    files=$(find "$root/new/luci" "$root/new/tests" \( -name '*.h' -o -name '*.cpp' \) |
        awk 'END { print NR }')
    echo "$files source files" >"$logs/$step.count"
}

step_cargo() {
    cd "$root/new/app"
    export LUCI_BUILD_DIR=$root/new/build
    {
        cargo fmt --check
        cargo clippy --all-targets -- -D warnings
        cargo test
    } >"$log" 2>&1
    require_output "$log"
    local result passed ignored
    result=$(awk '/^test result:/ { passed += $4; ignored += $8 }
        END { print passed + 0, ignored + 0 }' "$log")
    read -r passed ignored <<<"$result"
    [ "$passed" -gt 0 ] || die "cargo ran no test"
    # The ignored ones need the files of a CTest run: its tests app and app_gpu.
    echo "$passed tests ($ignored ignored, run by ctest)" >"$logs/$step.count"
}

step_exports() {
    local build library symbols other total=0
    local builds=("$root/new/build")
    [ "$cpu_only" = 1 ] || builds+=("$root/new/build-hip")
    : >"$log"
    for build in "${builds[@]}"; do
        library=$build/luci/c_api/libluci.so
        symbols=$(nm -D --defined-only "$library" 2>>"$log")
        printf '%s\n' "$library" "$symbols" >>"$log"
        other=$(awk 'NF && $NF !~ /^luci_/' <<<"$symbols")
        [ -z "$other" ] || die "$library exports other symbols than luci_*"
        symbols=$(awk 'NF { n++ } END { print n + 0 }' <<<"$symbols")
        [ "$symbols" -gt 0 ] || die "$library exports nothing"
        total=$((total + symbols))
    done
    echo "$total symbols" >"$logs/$step.count"
}

steps=(build ctest_cpu)
[ "$cpu_only" = 1 ] || steps+=(ctest_gpu ctest_gpu_no_graphs)
steps+=(clang_tidy ci cargo exports)

for step in "${steps[@]}"; do
    log=$logs/$step.log
    rm -f "$log" "$logs/$step.count"
    start=$SECONDS
    # Not in a condition, or set -e would not hold in the step.
    set +e
    (
        set -e
        "step_$step"
        # Without the lock: a child that a test leaves behind must not hold it.
    ) 9>&-
    code=$?
    set -e
    if [ "$code" = 0 ] && ! grep -qE '^[1-9]' "$logs/$step.count" 2>/dev/null; then
        printf 'check.sh: the step checked nothing\n' >>"$log"
        code=1
    fi
    seconds=$((SECONDS - start))
    if [ "$code" != 0 ]; then
        echo "$step: FAILED, ${seconds} s, $log"
        # What the script says, then the lines that name a failure.
        awk '/^check.sh: / { own[++o] = $0; next }
             /error|warning:|\*\*\*|Failed|FAILED|Exception|panicked|did not|^Diff in/ { seen[++s] = $0 }
             { last[NR % 20] = $0 }
             END {
                 for (i = 1; i <= o && n < 20; i++) { print own[i]; n++ }
                 for (i = 1; i <= s && n < 20; i++) { print seen[i]; n++ }
                 if (!s) for (i = NR - 19; i <= NR && n < 20; i++) if (i > 0) { print last[i % 20]; n++ }
             }' "$log" || echo "no log"
        echo "CHECK FAILED: $step, code $code"
        exit "$code"
    fi
    echo "$step: ok, $(cat "$logs/$step.count"), ${seconds} s, $log"
done

left_out="real models, CUDA, fixtures unchanged, the search for friend, shared_ptr and NOLINT, the graph hashes by value"
[ "$cpu_only" = 0 ] || left_out="$left_out, the HIP build, the GPU tests, the exports of the HIP build"
echo "NO FAILURE FOUND in ${steps[*]}. NOT CHECKED: $left_out"
