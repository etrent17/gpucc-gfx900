#!/usr/bin/env bash
#
# Stage 5.2 hardware test: 2-worker parser + scheduler breadcrumbs.
#
# Handoff next step: the GPUCC_PARSE_SERIALIZE_FUNCS=1 / 2-worker experiment
# STILL faulted (illegal memory access at the Phase-1 parse launch), so the
# race is OUTSIDE the serialized run_full_func() body. This test runs the
# compiler on tests/c99_torture.c with exactly 2 parser workers and
# GPUCC_PARSE_SCHED_DEBUG=1, using the loop-enter breadcrumb staged at the
# earliest shared boundary of the Phase-1 bulk scheduler, to decide whether
# the fault happens:
#
#   - BEFORE the loop-enter breadcrumb -> race is in a pre-loop shared op
#     (SMID read, solo/heavy-armed election, skeleton drain, chunk claims)
#   - AFTER  the loop-enter breadcrumb -> race is inside the bulk queue loop
#     (d_next_job / d_job_par_id / d_heavy_armed / d_par_sched)
#
# Usage:
#   ./scripts/test_sched_breadcrumbs.sh             # 3 runs of the 2-worker test
#   REPEATS=5 ./scripts/test_sched_breadcrumbs.sh   # more repeats
#   CONTROL=1 ./scripts/test_sched_breadcrumbs.sh   # also run 1-worker baseline
#   SKIP_GPU_CHECK=1 ./scripts/test_sched_breadcrumbs.sh
#
# NOTE: GPU printf buffers are discarded when a kernel faults. If a faulting
# run shows zero [PARSE-SCHED] lines, the verdict is FAULT_NO_BREADCRUMB
# (inconclusive: buffer lost on fault), NOT "pre-loop". In that case the
# next step is a device-side breadcrumb ring buffer in host-mapped memory
# (which survives faults) instead of printf.
#
# All logs land in build/sched-breadcrumb-logs/<timestamp>/.

set -u
cd "$(dirname "$0")/.." || exit 1

REPEATS="${REPEATS:-3}"
CONTROL="${CONTROL:-0}"
STAMP="$(date +%Y%m%d-%H%M%S)"
LOGDIR="build/sched-breadcrumb-logs/$STAMP"
mkdir -p "$LOGDIR"

HIPCC_BIN="${HIPCC:-/opt/rocm/bin/hipcc}"

# ---------------------------------------------------------------- preflight
fail=0

if [ ! -x "$HIPCC_BIN" ]; then
    echo "ERROR: hipcc not found at $HIPCC_BIN (set HIPCC=... to override)"
    fail=1
fi

# The staged instrumentation must be present in the working tree.
if ! grep -q 'loop-enter wid=' src/arch_d.cu; then
    echo "ERROR: loop-enter breadcrumb missing from src/arch_d.cu."
    echo "       This test requires the uncommitted instrumentation staged in the"
    echo "       working tree (loop-enter printf + multi-worker SCHED_DEBUG gating)."
    fail=1
fi
if grep -q 'single_worker && getenv("GPUCC_PARSE_SCHED_DEBUG")' src/arch_d.cu; then
    echo "ERROR: GPUCC_PARSE_SCHED_DEBUG is still gated on single_worker;"
    echo "       a 2-worker run would produce no breadcrumbs. Un-stage the gating change."
    fail=1
fi

# GPU access check (a HIP init failure would masquerade as a parser fault).
if [ "${SKIP_GPU_CHECK:-0}" != "1" ]; then
    if [ ! -r /dev/kfd ] || [ ! -w /dev/kfd ]; then
        echo "ERROR: no read/write access to /dev/kfd (add user to render/video group,"
        echo "       or set SKIP_GPU_CHECK=1 to run anyway)."
        fail=1
    fi
fi

if [ "$fail" -ne 0 ]; then
    exit 1
fi

{
    echo "date:        $(date -Is)"
    echo "git HEAD:    $(git rev-parse HEAD 2>/dev/null || echo 'unknown')"
    echo "git branch:  $(git rev-parse --abbrev-ref HEAD 2>/dev/null || echo 'unknown')"
    echo "git status:"
    git status --short 2>/dev/null || true
    echo "REPEATS=$REPEATS CONTROL=$CONTROL"
    echo "kernel:      $(uname -a)"
} > "$LOGDIR/env.txt"

# ---------------------------------------------------------------- build
echo "==> Building (log: $LOGDIR/build.log)"
if ! make > "$LOGDIR/build.log" 2>&1; then
    echo "ERROR: build failed. Last 20 lines:"
    tail -20 "$LOGDIR/build.log"
    exit 1
fi

# ---------------------------------------------------------------- run helper
# classify <log> <compile_rc>
classify() {
    local log="$1" rc="$2"
    if [ "$rc" -eq 0 ]; then
        echo "COMPILE_OK"
        return
    fi
    local n_sched n_loop
    n_sched=$(grep -c '\[PARSE-SCHED\]' "$log" 2>/dev/null || true)
    n_loop=$(grep -c 'loop-enter' "$log" 2>/dev/null || true)
    n_sched=${n_sched:-0}
    n_loop=${n_loop:-0}
    if [ "$n_sched" -eq 0 ]; then
        echo "FAULT_NO_BREADCRUMB"
    elif [ "$n_loop" -eq 0 ]; then
        echo "FAULT_PRE_LOOP"
    else
        echo "FAULT_IN_LOOP"
    fi
}

# run_once <tag> <max_workers>
run_once() {
    local tag="$1" workers="$2"
    local log="$LOGDIR/run-$tag.log"

    echo "==> [$tag] compiling tests/c99_torture.c with GPUCC_PARSE_MAX_WORKERS=$workers + breadcrumbs"
    GPUCC_PARSE_MAX_WORKERS="$workers" \
    GPUCC_PARSE_SCHED_DEBUG=1 \
    GPUCC_PARSE_DEBUG=1 \
        ./build/gpucc-gfx900 tests/c99_torture.c -lm -o "build/test_c99_torture_$tag" \
        > "$log" 2>&1
    local rc=$?

    local verdict
    verdict=$(classify "$log" "$rc")

    local torture="n/a"
    if [ "$rc" -eq 0 ]; then
        ./build/test_c99_torture_"$tag" > "$LOGDIR/run-$tag.torture.log" 2>&1
        local trc=$?
        torture=$(grep -o '[0-9]* PASSED, [0-9]* FAILED' "$LOGDIR/run-$tag.torture.log" | tail -1)
        [ -n "$torture" ] || torture="no-summary(rc=$trc)"
    fi

    echo "    [$tag] compile rc=$rc verdict=$verdict torture='${torture}'"
    echo "$tag $workers $rc $verdict $torture" >> "$LOGDIR/results.txt"
}

: > "$LOGDIR/results.txt"

# ---------------------------------------------------------------- experiments
for i in $(seq 1 "$REPEATS"); do
    run_once "w2-run$i" 2
done

if [ "$CONTROL" = "1" ]; then
    run_once "w1-control" 1
fi

# ---------------------------------------------------------------- summary
echo
echo "================ SUMMARY ================"
column -t "$LOGDIR/results.txt" 2>/dev/null || cat "$LOGDIR/results.txt"
echo
echo "Logs: $LOGDIR"
echo
echo "Interpretation:"
echo "  FAULT_PRE_LOOP       Race is in a PRE-LOOP shared op (SMID read, solo/heavy-armed"
echo "                       election, skeleton drain, chunk claims). Next: instrument those"
echo "                       boundaries one at a time (queue ownership, d_next_job,"
echo "                       d_job_par_id, d_heavy_armed)."
echo "  FAULT_IN_LOOP        Workers reached the bulk loop; race is in queue/claim state"
echo "                       (d_next_job, d_job_par_id, d_heavy_armed, d_par_sched)."
echo "  FAULT_NO_BREADCRUMB  Inconclusive: GPU printf buffer is discarded when the kernel"
echo "                       faults. Next: device-side breadcrumb ring buffer in"
echo "                       host-mapped memory (survives faults), read back after the fault."
echo "  COMPILE_OK           No fault this run. If ALL runs are COMPILE_OK the fault did"
echo "                       not reproduce; increase REPEATS (e.g. REPEATS=10)."
echo "  torture='39 PASSED, 0 FAILED' on a COMPILE_OK run matches the GCC oracle."
