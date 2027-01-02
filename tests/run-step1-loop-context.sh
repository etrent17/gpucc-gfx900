#!/usr/bin/env bash
# Step 1 harness: test whether loop context is essential for the va_arg fault.
# Uses the plain binary at build/gpucc-gfx900 (zero-build).
#
# Runs 5 attempts each on four fixtures:
#   step1-straight.c  — straight-line two va_arg calls (no loop)
#   step1-while.c     — braced while body
#   step1-if.c        — if body
#   step1-for.c       — for body
#
# Usage:
#   bash tests/run-step1-loop-context.sh

set -uo pipefail

bin=${GPUCC_BIN:-$(pwd)/build/gpucc-gfx900}
[[ -x "$bin" ]] || { echo "GPUCC_BIN must name an executable compiler" >&2; exit 2; }
bin=$(readlink -f "$bin")

rounds=${ROUNDS:-5}
stamp=$(date -u +%Y%m%dT%H%M%SZ)
out=logs/step1-loop-context-$stamp.$$
mkdir -p "$out" || exit 2
chmod 755 "$out"

{
    printf 'started_utc=%s\n' "$stamp"
    printf 'branch='; git branch --show-current 2>/dev/null || echo unknown
    printf 'head=';   git rev-parse HEAD 2>/dev/null || echo unknown
    printf 'compiler=%s\n' "$bin"
    printf 'compiler_sha256='; sha256sum "$bin"
    printf 'rounds=%s\n' "$rounds"
} >"$out/manifest.txt"

if ! grep -aFq '[PARSE-JOB] begin' "$bin"; then
    printf 'Binary lacks the serialized job diagnostic: %s\n' "$bin" | tee -a "$out/manifest.txt"
    exit 2
fi

# Fixtures (relative to repo root)
fixtures="step1-straight step1-while step1-if step1-for"

fail=0
for round in $(seq 1 "$rounds"); do
    for name in $fixtures; do
        prefix="$out/$round-$name"
        ulimit -c 0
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
            GPUCC_PARSE_SINGLE_WARP=1 \
            timeout 600s "$bin" "tests/$name.c" -o "$prefix.out" --profile >"$prefix.log" 2>&1
        rc=$?
        began=no; complete=no; fault=no
        grep -E '^\[PARSE-JOB\] begin .* name=vaarg_' "$prefix.log" >/dev/null && began=yes
        grep -Fq '[PARSE-JOB] serialized dispatch complete jobs=' "$prefix.log" && complete=yes
        grep -E 'Memory Fault|\[GPU ERROR\]' "$prefix.log" >/dev/null && fault=yes
        printf 'round=%s case=%s rc=%s target_began=%s serialized_complete=%s gpu_fault=%s out_nonempty=%s\n' \
            "$round" "$name" "$rc" "$began" "$complete" "$fault" \
            "$([[ -s $prefix.out ]] && echo yes || echo no)" | tee -a "$out/manifest.txt"
        {
            printf 'round=%s case=%s records:\n' "$round" "$name"
            grep -E '^\[PARSE-JOB\] (begin|pass)' "$prefix.log" || printf '  <none>\n'
        } >>"$out/manifest.txt"
        if [[ $rc != 0 || $began != yes || $complete != yes || ! -s $prefix.out ]]; then fail=1; fi
    done
done

chmod -R a+rX "$out"
printf 'Evidence: %s\n' "$out"
exit "$fail"
