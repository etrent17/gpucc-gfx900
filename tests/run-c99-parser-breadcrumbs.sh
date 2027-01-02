#!/usr/bin/env bash
# Rebuild with bounded host-mapped parser breadcrumbs and reproduce the C99 failure once.
set -uo pipefail
cd "$(dirname "$0")/.."

stamp=$(date -u +%Y%m%dT%H%M%SZ)
out="logs/c99-parser-breadcrumbs-$stamp"
mkdir -p "$out"
manifest="$out/manifest.txt"
build_log="$out/build.log"
run_log="$out/run.log"

{
    printf 'started_utc=%s\n' "$stamp"
    printf 'branch='
    git branch --show-current
    printf 'head='
    git rev-parse HEAD
    printf 'worktree_status_begin\n'
    git status --short
    printf 'worktree_status_end\n'
    printf 'hipcc='
    command -v hipcc || true
    hipcc --version 2>&1 || true
} >"$manifest"

if [[ -x build/gpucc-gfx900 ]]; then
    backup="build/gpucc-gfx900.pre-c99-bc-$stamp"
    cp -p build/gpucc-gfx900 "$backup" || exit 2
    printf 'pre_instrumentation_binary=%s\n' "$backup" | tee -a "$manifest"
else
    printf 'pre_instrumentation_binary=missing\n' | tee -a "$manifest"
fi

printf 'Building with GPUCC_PARSE_BC; full build log: %s\n' "$build_log"
timeout 1800s make -B hip-compiler-build HIPFLAGS="-O0 -std=c++17 -DGPUCC_PARSE_BC" >"$build_log" 2>&1
build_rc=$?
printf 'instrumented_build_exit=%s\n' "$build_rc" | tee -a "$manifest"
tail -n 50 "$build_log"
if [[ "$build_rc" -ne 0 ]]; then
    printf 'Skipping run because instrumented build failed. Evidence: %s\n' "$out"
    exit "$build_rc"
fi

printf 'Running C99 torture fixture once; full run log: %s\n' "$run_log"
env \
    -u GPUCC_PARSE_DIRECT_JID \
    -u GPUCC_PARSE_PHASE1_JID \
    -u GPUCC_PARSE_SCHED_DEBUG \
    -u GPUCC_PARSE_SINGLE_WORKER \
    -u GPUCC_PARSE_SERIALIZE_FUNCS \
    -u GPUCC_PARSE_SERIALIZE_BULK \
    -u GPUCC_PARSE_BULK_WORKER \
    -u GPUCC_PARSE_BULK_LIMIT \
    -u GPUCC_PARSE_DISABLE_SOLO_QUEUE \
    GPUCC_PARSE_DEBUG=1 \
    GPUCC_PARSE_SINGLE_WARP=1 \
    GPUCC_PARSE_LPW=1 \
    GPUCC_TRACE=1 \
    timeout 600s ./build/gpucc-gfx900 tests/c99_torture.c -lm -o "$out/c99_torture" --profile >"$run_log" 2>&1
run_rc=$?
printf 'c99_torture_exit=%s\n' "$run_rc" | tee -a "$manifest"
printf 'instrumented_compiler_sha256='
sha256sum build/gpucc-gfx900 | tee -a "$manifest"
grep -E '\[PARSE-BC\]|\[PARSE-DEBUG\]|GPU ERROR|private_seg_size|Code=' "$run_log" || true
printf 'Evidence: %s\n' "$out"
exit "$run_rc"
