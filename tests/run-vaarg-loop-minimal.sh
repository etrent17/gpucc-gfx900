#!/usr/bin/env bash
# Isolate va_arg in a loop from va_arg immediately after each loop kind.
set -uo pipefail
cd "$(dirname "$0")/.."

stamp=$(date -u +%Y%m%dT%H%M%SZ)
out="logs/vaarg-loop-boundary-$stamp"
mkdir -p "$out"
bin=./build/gpucc-gfx900
manifest="$out/manifest.txt"

if [[ ! -x "$bin" ]]; then
    printf 'Missing executable compiler: %s\n' "$bin" | tee "$manifest"
    exit 2
fi

cat >"$out/01-plain-loop.c" <<'EOF'
int plain_loop(int n) {
    int value = 0;
    while (value < n) ++value;
    return value;
}
int main(void) { return 0; }
EOF

cat >"$out/02-vaarg-in-while.c" <<'EOF'
#include <stdarg.h>
int vaarg_in_while(int n, ...) {
    va_list ap;
    va_start(ap, n);
    int i = 0;
    int sum = 0;
    while (i < n) {
        sum += va_arg(ap, int);
        ++i;
    }
    va_end(ap);
    return sum;
}
int main(void) { return 0; }
EOF

cat >"$out/03-vaarg-after-while.c" <<'EOF'
#include <stdarg.h>
int vaarg_after_while(int n, ...) {
    va_list ap;
    va_start(ap, n);
    int i = 0;
    while (i < n) ++i;
    int value = va_arg(ap, int);
    va_end(ap);
    return value;
}
int main(void) { return 0; }
EOF

cat >"$out/04-vaarg-after-for.c" <<'EOF'
#include <stdarg.h>
int vaarg_after_for(int n, ...) {
    va_list ap;
    va_start(ap, n);
    for (int i = 0; i < n; ++i) { }
    int value = va_arg(ap, int);
    va_end(ap);
    return value;
}
int main(void) { return 0; }
EOF

printf 'started_utc=%s\n' "$stamp" | tee "$manifest"
printf 'branch=%s\n' "$(git branch --show-current)" | tee -a "$manifest"
printf 'head=%s\n' "$(git rev-parse HEAD)" | tee -a "$manifest"
printf 'compiler_sha256=%s\n' "$(sha256sum "$bin" | awk '{print $1}')" | tee -a "$manifest"

status=0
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
    case "$name:$rc" in
        01-plain-loop:0|02-vaarg-in-while:0|03-vaarg-after-while:1|04-vaarg-after-for:0) ;;
        *) status=1 ;;
    esac
done

printf 'expected_statuses=plain-loop:0 vaarg-in-while:0 vaarg-after-while:1 vaarg-after-for:0\n' | tee -a "$manifest"
printf 'Evidence: %s\n' "$out"
exit "$status"
