#!/usr/bin/env bash
# Compare minimal and expanded variadic fixtures with the failing C99 torture reference.
set -uo pipefail
cd "$(dirname "$0")/.."

stamp=$(date -u +%Y%m%dT%H%M%SZ)
out="logs/variadic-fixture-compare-$stamp"
mkdir -p "$out"
manifest="$out/manifest.txt"
build_log="$out/build.log"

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
    backup="build/gpucc-gfx900.pre-varargs-compare-$stamp"
    cp -p build/gpucc-gfx900 "$backup" || exit 2
    printf 'pre_instrumentation_binary=%s\n' "$backup" | tee -a "$manifest"
else
    printf 'pre_instrumentation_binary=missing\n' | tee -a "$manifest"
fi

printf 'Building with GPUCC_PARSE_BC; full build log: %s\n' "$build_log"
timeout 1800s make -B hip-compiler-build HIPFLAGS="-O0 -std=c++17 -DGPUCC_PARSE_BC" >"$build_log" 2>&1
build_rc=$?
printf 'instrumented_build_exit=%s\n' "$build_rc" | tee -a "$manifest"
tail -n 40 "$build_log"
if [[ "$build_rc" -ne 0 ]]; then
    printf 'Skipping fixtures because instrumented build failed. Evidence: %s\n' "$out"
    exit "$build_rc"
fi

fail=0
for fixture in tests/min_va_nocall.c tests/min_va_parallel.c tests/c99_torture.c; do
    name=$(basename "$fixture" .c)
    log="$out/$name.log"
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
        timeout 600s ./build/gpucc-gfx900 "$fixture" -lm -o "$out/$name" --profile >"$log" 2>&1
    rc=$?
    printf '%s exit=%s log=%s\n' "$fixture" "$rc" "$log" | tee -a "$manifest"
    grep -E '\[PARSE-BC\]|\[PARSE-DEBUG\]|GPU ERROR|private_seg_size|Code=' "$log" || true
    if [[ "$rc" -ne 0 ]]; then fail=1; fi
done

printf 'instrumented_compiler_sha256='
sha256sum build/gpucc-gfx900 | tee -a "$manifest"
printf 'Evidence: %s\n' "$out"
exit "$fail"
