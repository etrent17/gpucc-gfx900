#!/usr/bin/env bash
# Rebuild the production compiler and run the repository's end-to-end C suites.
# Logs and generated binaries are kept under the checkout; this script does not clean them.
set -uo pipefail
cd "$(dirname "$0")/.."

stamp=$(date -u +%Y%m%dT%H%M%SZ)
out="logs/production-smoke-$stamp"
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
    printf 'hipcc='
    command -v hipcc || true
    hipcc --version 2>&1 || true
} >"$manifest"

printf 'Results: %s\n' "$out"
printf 'Rebuilding compiler and running make test; full output: %s\n' "$log"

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
    -u GPUCC_PARSE_DEBUG \
    -u GPUCC_PARSE_SINGLE_WARP \
    -u GPUCC_PARSE_LPW \
    -u GPUCC_PARSE_MAX_WORKERS \
    -u GPUCC_PARSE_GRID_BLOCKS \
    -u GPUCC_TRACE \
    timeout 1800s make -B test HIPFLAGS="-O0 -std=c++17" >"$log" 2>&1
rc=$?

{
    printf 'make_test_exit=%s\n' "$rc"
    if [[ -x build/gpucc-gfx900 ]]; then
        printf 'compiler_sha256='
        sha256sum build/gpucc-gfx900
    else
        printf 'compiler_binary=missing\n'
    fi
} | tee -a "$manifest"

tail -n 80 "$log"
printf 'Evidence: %s\n' "$out"
exit "$rc"
