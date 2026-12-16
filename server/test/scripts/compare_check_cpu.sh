#!/usr/bin/env bash
# SPDX-License-Identifier: Apache-2.0
#
# Runs the check-cpu target N times on a base ref (default origin/main) and N
# times on the current checkout, then reports, per run, which tests failed and
# which were skipped (skipped is not passed), plus a fail count per test.
# Use it to tell whether local check-cpu failures also happen without a change.
#
#   bash server/test/scripts/compare_check_cpu.sh [-b BASE_REF] [-n RUNS] [-o OUT_DIR] [-- CMAKE_ARGS...]
#
#   -b  base ref to compare against             (default: origin/main)
#   -n  runs per side                           (default: 3)
#   -o  where worktree, builds and logs go      (default: $TMPDIR/luce-check-cpu-compare)
#   --  extra cmake configure args for BOTH builds, e.g.
#       -- -DLUCE_GPU_BACKEND=hip -DLUCE_HIP_ARCHITECTURES=gfx1201 -DLUCE_ENABLE_BSA=OFF -DLUCE_FA_ALL_QUANTS=OFF
#
# The current checkout is built in server/build-compare (not your usual build
# dir). The environment is passed through unchanged: set or unset
# HIP_VISIBLE_DEVICES / CUDA_VISIBLE_DEVICES yourself, and keep it the same as
# in the run you are comparing with. Sides run one after another so the
# machine load is comparable.
#
# Exits 0 once both sides have run, whatever the tests did: read the summary.
# A non-zero exit means the script itself failed (bad ref, configure failure).

set -uo pipefail

base_ref=origin/main
runs=3
out="${TMPDIR:-/tmp}/luce-check-cpu-compare"
while getopts "b:n:o:" opt; do
    case $opt in
        b) base_ref=$OPTARG ;;
        n) runs=$OPTARG ;;
        o) out=$OPTARG ;;
        *) sed -n '4,20p' "$0"; exit 2 ;;
    esac
done
shift $((OPTIND - 1))
[ "${1:-}" = "--" ] && shift
cmake_args=(-G Ninja -DCMAKE_BUILD_TYPE=Release -DLUCE_TESTS=ON "$@")

repo=$(git rev-parse --show-toplevel) || exit 1
base_sha=$(git -C "$repo" rev-parse --verify "$base_ref^{commit}") || exit 1
head_sha=$(git -C "$repo" rev-parse HEAD)
# The head side builds the working tree, which may differ from HEAD.
head_label="working tree at HEAD $head_sha"
[ -n "$(git -C "$repo" status --porcelain)" ] && head_label="$head_label, with uncommitted changes"
mkdir -p "$out"
wt="$out/base-worktree"

git -C "$repo" worktree prune
if [ -d "$wt" ]; then
    git -C "$wt" checkout -q --detach "$base_sha" || exit 1
else
    git -C "$repo" worktree add -q --detach "$wt" "$base_sha" || exit 1
fi

configure() { # src_dir build_dir log
    cmake -S "$1" -B "$2" "${cmake_args[@]}" > "$3" 2>&1 || { echo "configure failed, see $3" >&2; exit 1; }
}
configure "$wt/server" "$wt/server/build-compare" "$out/base_configure.log"
configure "$repo/server" "$repo/server/build-compare" "$out/head_configure.log"

run_side() { # name build_dir
    local i
    for ((i = 1; i <= runs; ++i)); do
        echo "[$1] run $i/$runs" >&2
        cmake --build "$2" --target check-cpu > "$out/$1_run$i.log" 2>&1
        echo "exit=$?" >> "$out/$1_run$i.log"
    done
}
run_side base "$wt/server/build-compare"
run_side head "$repo/server/build-compare"

# Failed tests: the "The following tests FAILED:" block. Skipped: ctest
# "***Skipped" / "***Not Run" result lines.
# Each returns 0 when nothing matches: grep's 1 would otherwise fail the
# pipeline under pipefail and become the script's exit status.
failed() { sed -n '/The following tests FAILED:/,/^Errors while running CTest/p' "$1" | grep -E '^\s+[0-9]+ - ' | sed -E 's/^\s+[0-9]+ - //; s/ \(.*$//'; return 0; }
skipped() { grep -E 'Test +#[0-9]+: .*\*\*\*(Skipped|Not Run)' "$1" | sed -E 's/.*Test +#[0-9]+: ([^ ]+) .*/\1/'; return 0; }
summary() { grep -E 'tests passed|tests failed out of' "$1" | tail -1; return 0; }

{
    echo "base $base_ref = $base_sha"
    echo "head = $head_label"
    echo "runs per side: $runs; HIP_VISIBLE_DEVICES=${HIP_VISIBLE_DEVICES-<unset>} CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES-<unset>}"
    for side in base head; do
        for ((i = 1; i <= runs; ++i)); do
            log="$out/${side}_run$i.log"
            echo
            echo "== $side run $i: $(summary "$log") ($(tail -1 "$log"))"
            echo "-- failed:";  failed "$log"  | sed 's/^/   /'
            echo "-- skipped:"; skipped "$log" | sort | sed 's/^/   /'
        done
    done
    echo
    echo "== fail count per test (base / head, out of $runs each)"
    for f in "$out"/*_run*.log; do failed "$f"; done | sort -u | while read -r t; do
        b=0; h=0
        for ((i = 1; i <= runs; ++i)); do
            failed "$out/base_run$i.log" | grep -qxF "$t" && b=$((b + 1))
            failed "$out/head_run$i.log" | grep -qxF "$t" && h=$((h + 1))
        done
        echo "   $b / $h  $t"
    done
} | tee "$out/summary.txt"
