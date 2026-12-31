#!/usr/bin/env bash
# Preserve compiler provenance and full output for the existing parser differential matrix.
set -uo pipefail
cd "$(dirname "$0")/.."

stamp=$(date -u +%Y%m%dT%H%M%SZ)
out="logs/parser-matrix-evidence-$stamp"
mkdir -p "$out"
manifest="$out/manifest.txt"
log="$out/matrix.log"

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
    if [[ -x build/gpucc-gfx900 ]]; then
        printf 'compiler_sha256='
        sha256sum build/gpucc-gfx900
    else
        printf 'compiler_binary=missing\n'
    fi
} >"$manifest"

printf 'Running tests/gfx900-parser-matrix.sh; evidence: %s\n' "$out"
timeout 2400s bash tests/gfx900-parser-matrix.sh >"$log" 2>&1
rc=$?
printf 'matrix_exit=%s\n' "$rc" | tee -a "$manifest"
cat "$log"
printf 'Evidence: %s\n' "$out"
exit "$rc"
