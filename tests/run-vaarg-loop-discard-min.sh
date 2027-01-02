#!/usr/bin/env bash
# Compare the same while loop with a discarded or assigned va_arg result.
set -uo pipefail
cd "$(dirname "$0")/.." || exit 2

stamp=$(date -u +%Y%m%dT%H%M%SZ)
mkdir -p logs || exit 2
out=$(mktemp -d "logs/vaarg-while-pair-$stamp.XXXXXX") || exit 2
manifest="$out/manifest.txt"
bin=${GPUCC_BIN:-./build/gpucc-gfx900}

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

cat >"$out/discard.c" <<'EOF'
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

# Keep the function name, surrounding statements and loop header identical.
sed 's/^        va_arg(ap, int);$/        int value = va_arg(ap, int); (void)value;/' \
    "$out/discard.c" >"$out/assigned.c" || exit 2

if ! grep -aFq '[PARSE-JOB] begin' "$bin"; then
    printf 'Binary lacks the serialized job diagnostic: %s\n' "$bin" | tee -a "$manifest"
    exit 2
fi

fail=0
for round in 1 2 3 4; do
    cases=(discard assigned)
    if ((round % 2 == 0)); then cases=(assigned discard); fi
    for name in "${cases[@]}"; do
        prefix="$out/$round-$name"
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
            timeout 600s "$bin" "$out/$name.c" -o "$prefix.out" --profile >"$prefix.log" 2>&1
        rc=$?
        began=no
        complete=no
        if grep -E '^\[PARSE-JOB\] begin .* name=vaarg_discard_while ' "$prefix.log" >/dev/null; then began=yes; fi
        if grep -Fq '[PARSE-JOB] serialized dispatch complete jobs=' "$prefix.log"; then complete=yes; fi
        printf 'round=%s case=%s rc=%s target_began=%s serialized_complete=%s log=%s.log\n' \
            "$round" "$name" "$rc" "$began" "$complete" "$prefix" | tee -a "$manifest"
        if [[ $rc != 0 || $began != yes || $complete != yes || ! -s "$prefix.out" ]]; then fail=1; fi
    done
done
printf 'Evidence: %s\n' "$out"
exit "$fail"
