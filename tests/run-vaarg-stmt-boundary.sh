#!/usr/bin/env bash
# Bisect the generic expression-statement boundary with bounded parser breadcrumbs.
# Core dumps are prohibited on this host; keep the zero limit for every child process.
set -uo pipefail
ulimit -c 0 || exit 2
cd "$(dirname "$0")/.."

stamp=$(date -u +%Y%m%dT%H%M%SZ)
out="logs/vaarg-stmt-boundary-$stamp"
mkdir -p "$out"
manifest="$out/manifest.txt"
build_log="$out/build.log"
matrix_log="$out/matrix.log"

{
    printf 'started_utc=%s\n' "$stamp"
    printf 'branch='
    git -c safe.directory='*' branch --show-current
    printf 'head='
    git -c safe.directory='*' rev-parse HEAD
    printf 'core_limit='
    ulimit -c
    printf 'worktree_status_begin\n'
    git -c safe.directory='*' status --short
    printf 'worktree_status_end\n'
} >"$manifest"

if [[ -x build/gpucc-gfx900 ]]; then
    backup="build/gpucc-gfx900.pre-stmt-bc-$stamp"
    cp -p build/gpucc-gfx900 "$backup" || exit 2
    printf 'pre_instrumentation_binary=%s\n' "$backup" | tee -a "$manifest"
fi

printf 'Building bounded statement-boundary breadcrumbs. Full build log: %s\n' "$build_log"
timeout 1800s make -B hip-compiler-build HIPFLAGS="-O0 -std=c++17 -DGPUCC_PARSE_BC" >"$build_log" 2>&1
build_rc=$?
printf 'instrumented_build_exit=%s\n' "$build_rc" | tee -a "$manifest"
tail -n 40 "$build_log"
if [[ "$build_rc" -ne 0 ]]; then
    printf 'Evidence: %s\n' "$out"
    exit "$build_rc"
fi

export GPUCC_PARSE_DEBUG=1
ulimit -c 0
ROUNDS=5 CONSTRUCTS=flat COUNTS=1 USE="discard assign" MODES=main SINGLE_WARP=1 \
    timeout 2400s bash tests/run-vaarg-matched-matrix.sh >"$matrix_log" 2>&1
matrix_rc=$?
printf 'matrix_exit=%s\n' "$matrix_rc" | tee -a "$manifest"
cat "$matrix_log"
printf 'Evidence: %s\n' "$out"
exit "$matrix_rc"
