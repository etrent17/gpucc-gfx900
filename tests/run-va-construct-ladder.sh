#!/usr/bin/env bash
# Find the first variadic construct that fails under serialized per-job parsing.
set -uo pipefail
cd "$(dirname "$0")/.."

stamp=$(date -u +%Y%m%dT%H%M%SZ)
out="logs/va-construct-ladder-$stamp"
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
    if [[ -x /opt/rocm/bin/hipcc ]]; then
        /opt/rocm/bin/hipcc --version 2>&1
    fi
} >"$manifest"

if [[ ! -x "$bin" ]]; then
    printf 'Missing executable compiler: %s\n' "$bin" | tee -a "$manifest"
    exit 2
fi

cat >"$out/01-variadic-signature.c" <<'EOF'
int variadic_signature(int n, ...) { return n; }
int main(void) { return 0; }
EOF

cat >"$out/02-va-start-end.c" <<'EOF'
#include <stdarg.h>
int va_start_end(int n, ...) {
    va_list ap;
    va_start(ap, n);
    va_end(ap);
    return n;
}
int main(void) { return 0; }
EOF

cat >"$out/03-va-arg.c" <<'EOF'
#include <stdarg.h>
int va_arg_int(int n, ...) {
    va_list ap;
    va_start(ap, n);
    int value = va_arg(ap, int);
    va_end(ap);
    return value;
}
int main(void) { return 0; }
EOF

cat >"$out/04-original.c" <<'EOF'
#include <stdarg.h>
double sum_va_double(int n, ...) {
    va_list ap;
    va_start(ap, n);
    double sum = 0.0;
    for (int i = 0; i < n; ++i)
        sum += va_arg(ap, double);
    va_end(ap);
    return sum;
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
    grep -E '\[PARSE-JOB\]|GPU ERROR|private_seg_size|Code=' "$log" || true
    if [[ "$rc" -ne 0 ]]; then fail=1; fi
done

printf 'Evidence: %s\n' "$out"
exit "$fail"
