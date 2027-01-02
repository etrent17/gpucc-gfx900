#!/usr/bin/env bash
# Run the smallest variadic reproducer through the existing per-job serialized diagnostic.
set -uo pipefail
cd "$(dirname "$0")/.."

stamp=$(date -u +%Y%m%dT%H%M%SZ)
out="logs/min-va-job-debug-$stamp"
mkdir -p "$out"
manifest="$out/manifest.txt"
log="$out/run.log"

{
    printf 'started_utc=%s\n' "$stamp"
    printf 'branch='
    git branch --show-current
    printf 'head='
    git rev-parse HEAD
    printf 'worktree_status_begin\n'
    git status --short
    printf 'worktree_status_end\n'
    if [[ -x build/gpucc-gfx900 ]]; then
        printf 'compiler_sha256='
        sha256sum build/gpucc-gfx900
    else
        printf 'compiler_binary=missing\n'
    fi
} >"$manifest"

if [[ ! -x build/gpucc-gfx900 ]]; then
    printf 'Missing executable compiler: build/gpucc-gfx900\n' | tee -a "$manifest"
    exit 2
fi

printf 'Running min_va_nocall with GPUCC_PARSE_JOB_DEBUG; evidence: %s\n' "$out"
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
    GPUCC_PARSE_JOB_DEBUG=1 \
    GPUCC_TRACE=1 \
    timeout 600s ./build/gpucc-gfx900 tests/min_va_nocall.c -lm -o "$out/min_va_nocall" --profile >"$log" 2>&1
rc=$?
printf 'min_va_nocall_job_debug_exit=%s\n' "$rc" | tee -a "$manifest"
cat "$log"
printf 'Evidence: %s\n' "$out"
exit "$rc"
