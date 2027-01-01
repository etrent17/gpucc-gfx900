#!/usr/bin/env bash
# Minimal regression for discarded va_arg expressions inside loop bodies.
set -uo pipefail
cd "$(dirname "$0")/.."

stamp=$(date -u +%Y%m%dT%H%M%SZ)
out="logs/vaarg-loop-discard-min-$stamp"
mkdir -p "$out"
manifest="$out/manifest.txt"
bin=./build/gpucc-gfx900

{
    printf 'started_utc=%s\n' "$stamp"
    printf 'branch='
    git branch --show-current
    printf 'head='
    git rev-parse HEAD
    printf 'worktree_status_begin\n'
    git status --short
    printf 'worktree_status_end\n'
    if [[ -x "$bin" ]]; then
        printf 'compiler_sha256='
        sha256sum "$bin"
    else
        printf 'compiler_binary=missing\n'
    fi
} >"$manifest"

if [[ ! -x "$bin" ]]; then
    printf 'Missing executable compiler: %s\n' "$bin" | tee -a "$manifest"
    exit 2
fi

cat >"$out/01-plain-loop.c" <<'EOF'
int plain_loop(int n) {
    int i = 0;
    while (i < n) ++i;
    return i;
}
int main(void) { return 0; }
EOF

cat >"$out/02-vaarg-discard-while.c" <<'EOF'
#include <stdarg.h>
int vaarg_discard_while(int n, ...) {
    va_list ap;
    va_start(ap, n);
    int i = 0;
    while (i < n) {
        va_arg(ap, int);
        ++i;
    }
    va_end(ap);
    return n;
}
int main(void) { return 0; }
EOF

cat >"$out/03-vaarg-discard-for.c" <<'EOF'
#include <stdarg.h>
int vaarg_discard_for(int n, ...) {
    va_list ap;
    va_start(ap, n);
    for (int i = 0; i < n; ++i)
        va_arg(ap, int);
    va_end(ap);
    return n;
}
int main(void) { return 0; }
EOF

cat >"$out/04-vaarg-after-loop.c" <<'EOF'
#include <stdarg.h>
int vaarg_after_loop(int n, ...) {
    va_list ap;
    va_start(ap, n);
    for (int i = 0; i < n; ++i) { }
    va_arg(ap, int);
    va_end(ap);
    return n;
}
int main(void) { return 0; }
EOF

fail=0
for fixture in "$out"/0*.c; do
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
        GPUCC_PARSE_JOB_DEBUG=1 \
        GPUCC_TRACE=1 \
        timeout 600s "$bin" "$fixture" -o "$out/$name.out" --profile >"$log" 2>&1
    rc=$?
    printf '%s exit=%s log=%s\n' "$name" "$rc" "$log" | tee -a "$manifest"
    grep -E '\\[PARSE-JOB\\]|GPU ERROR|private_seg_size|Code=' "$log" || true
    if [[ "$rc" -ne 0 ]]; then fail=1; fi
done

printf 'expected_statuses=all:0\n' | tee -a "$manifest"
printf 'Evidence: %s\n' "$out"
exit "$fail"
