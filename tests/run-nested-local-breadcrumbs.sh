#!/usr/bin/env bash
# Isolate local hash lookup/load for an inner-scope local.
set -uo pipefail
cd "$(dirname "$0")/.."

stamp=$(date -u +%Y%m%dT%H%M%SZ)
out="logs/nested-local-breadcrumbs-$stamp"
mkdir -p "$out"
bin=./build/gpucc-gfx900
manifest="$out/manifest.txt"

{
    printf 'started_utc=%s\n' "$stamp"
    printf 'branch='; git branch --show-current
    printf 'head='; git rev-parse HEAD
    printf 'compiler='; sha256sum "$bin" 2>/dev/null || true
} >"$manifest"

if [[ ! -x "$bin" ]]; then
    echo "Missing executable compiler: $bin" | tee -a "$manifest"
    exit 2
fi

cat >"$out/01-read-outer-local.c" <<'EOF'
int test(int n) {
    int outer = n;
    { (void)outer; }
    return n;
}
int main(void) { return 0; }
EOF

cat >"$out/02-read-inner-local.c" <<'EOF'
int test(int n) {
    { int inner = n; (void)inner; }
    return n;
}
int main(void) { return 0; }
EOF

cat >"$out/03-read-inner-expression.c" <<'EOF'
int test(int n) {
    { int inner = n; inner; }
    return n;
}
int main(void) { return 0; }
EOF

cat >"$out/04-void-cast-constant.c" <<'EOF'
int test(int n) {
    { (void)0; }
    return n;
}
int main(void) { return 0; }
EOF

cat >"$out/05-void-cast-parameter.c" <<'EOF'
int test(int n) {
    { (void)n; }
    return n;
}
int main(void) { return 0; }
EOF

cat >"$out/06-int-cast-parameter.c" <<'EOF'
int test(int n) {
    { (int)n; }
    return n;
}
int main(void) { return 0; }
EOF

cat >"$out/07-grouped-parameter.c" <<'EOF'
int test(int n) {
    { (n); }
    return n;
}
int main(void) { return 0; }
EOF

cat >"$out/08-grouped-constant.c" <<'EOF'
int test(int n) {
    { (0); }
    return n;
}
int main(void) { return 0; }
EOF

cat >"$out/09-root-void-cast.c" <<'EOF'
int test(int n) {
    (void)n;
    return n;
}
int main(void) { return 0; }
EOF

cat >"$out/10-root-int-cast.c" <<'EOF'
int test(int n) {
    (int)n;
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
        -u GPUCC_PARSE_JOB_DEBUG \
        GPUCC_PARSE_DEBUG=1 \
        GPUCC_TRACE=1 \
        timeout 600s "$bin" "$fixture" -o "$out/$name.out" --profile >"$log" 2>&1
    rc=$?
    printf '%s exit=%s log=%s\n' "$name" "$rc" "$log" | tee -a "$manifest"
    grep -E '\[PARSE-JOB\]|\[PARSE-BC\]|stack_requested|GPU ERROR|private_seg_size|Code=' "$log" || true
    if [[ "$rc" -ne 0 ]]; then fail=1; fi
done

# Re-run the root cast reproducer with the normal stack limit and larger limits.
for stack_bytes in 49152 65536 98304; do
    name="09-root-void-cast-stack-$stack_bytes"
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
        -u GPUCC_PARSE_JOB_DEBUG \
        GPUCC_PARSE_STACK_SIZE="$stack_bytes" \
        GPUCC_PARSE_DEBUG=1 \
        GPUCC_TRACE=1 \
        timeout 600s "$bin" "$out/09-root-void-cast.c" -o "$out/$name.out" --profile >"$log" 2>&1
    rc=$?
    printf '%s stack_bytes=%s exit=%s log=%s\n' "$name" "$stack_bytes" "$rc" "$log" | tee -a "$manifest"
    grep -E '\[PARSE-BC\]|stack_requested|GPU ERROR|private_seg_size|Code=' "$log" || true
done

printf 'Evidence: %s\n' "$out"
exit "$fail"
