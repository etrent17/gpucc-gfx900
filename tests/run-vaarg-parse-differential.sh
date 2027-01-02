#!/usr/bin/env bash
# Differential sweep for the gfx900 variadic-loop parser fault.
#
# DIAGNOSTIC ONLY - not a pass/fail gate. It compiles the SAME fixture with the
# SAME compiler binary under different runtime knobs and records which knob
# changes the outcome. Exit 0 means "sweep completed", not "the regression
# passes". The gate lives in tests/run-vaarg-loop-discard-min.sh.
#
# Purpose: the pinned regression fails with an explicit GPU memory fault inside
# k_arch_d_parse_to_ir<false,false> for the target function, but the identical
# job also succeeds (4-discard). The failure is therefore state dependent, not a
# static property of the fixture. This sweep separates the candidate mechanisms
# on one binary:
#
#   baseline       serialized job path, no extra knobs      (comparable to the
#                                                           pinned regression)
#   nobuiltin      same loop/declaration, va_arg() removed  builtin necessity
#   direct-jid0    one <<<1,32>>> launch, no name-kernel    harness vs kernel
#   single-worker  main path forced to grid=1, bdim=32      wave/lane count
#   single-warp    main path at bdim=32                    wave/lane count
#   phase1-jid0    that function alone on worker 0 + IR bump
#   parse-debug    named sync error + scratch sizing numbers
#   noreclaim      scratch allocator behaviour
#   lpw2/lpw4      FuncScratch pool sizing (slot aliasing)
#   grid1/grid3    block placement / scratch chunk assignment
#
# Usage:
#   GPUCC_BIN=/abs/path/gpucc-gfx900 bash tests/run-vaarg-parse-differential.sh
#   ROUNDS=4 GPUCC_BIN=... bash tests/run-vaarg-parse-differential.sh
#   EXPECT_SHA=<sha256> GPUCC_BIN=... bash ...   # refuse another binary
#
# Writes only logs/vaarg-parse-differential-<utc>.XXXXXX and leaves it a+rX so
# the evidence stays readable without root. Does not modify the checkout.
set -uo pipefail
cd "$(dirname "$0")/.." || exit 2

stamp=$(date -u +%Y%m%dT%H%M%SZ)
mkdir -p logs || exit 2
out=$(mktemp -d "logs/vaarg-parse-differential-$stamp.XXXXXX") || exit 2
chmod 755 "$out"
manifest="$out/manifest.txt"
bin=${GPUCC_BIN:-./build/gpucc-gfx900}
rounds=${ROUNDS:-3}

{
    printf 'started_utc=%s\n' "$stamp"
    printf 'branch='; git branch --show-current
    printf 'head=';   git rev-parse HEAD
    printf 'rounds=%s\n' "$rounds"
    printf 'compiler=%s\n' "$bin"
    if [[ -x $bin ]]; then
        printf 'compiler_sha256='; sha256sum "$bin"
    else
        printf 'compiler_binary=missing\n'
    fi
} >"$manifest"

if [[ ! -x $bin ]]; then
    printf 'Missing executable compiler: %s\n' "$bin" | tee -a "$manifest"
    exit 2
fi
if ! grep -aFq '[PARSE-JOB] begin' "$bin"; then
    printf 'Binary lacks the serialized job diagnostic: %s\n' "$bin" | tee -a "$manifest"
    exit 2
fi
if [[ -n ${EXPECT_SHA:-} ]]; then
    got=$(sha256sum "$bin" | awk '{print $1}')
    if [[ $got != "$EXPECT_SHA" ]]; then
        printf 'Binary hash mismatch: expected %s got %s\n' "$EXPECT_SHA" "$got" | tee -a "$manifest"
        exit 2
    fi
fi

# The target fixture, byte-identical to the regression's discard.c.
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

# Same function name, statements and loop header; only the builtin statement is
# replaced, keeping the local declaration shape of the assigned fixture.
sed 's/^        va_arg(ap, int);$/        int value = i + 1; (void)value;/' \
    "$out/discard.c" >"$out/nobuiltin.c"
if grep -qF 'va_arg(ap, int);' "$out/nobuiltin.c"; then
    printf 'sed failed to rewrite nobuiltin.c\n' | tee -a "$manifest"; exit 2
fi

summary="$out/summary.tsv"
: >"$summary"
printf 'tag\tpass\trc\tfault\tbegan\tcomplete\tout\ttype\n' >>"$summary"

attempt() {
    local tag=$1 fix=$2 pass=$3; shift 3
    local p="$out/$tag-$pass"
    # Same nine overrides the gate runner clears, so each variant starts clean.
    env \
        -u GPUCC_PARSE_DIRECT_JID \
        -u GPUCC_PARSE_PHASE1_JID \
        -u GPUCC_PARSE_SCHED_DEBUG \
        -u GPUCC_PARSE_SINGLE_WORKER \
        -u GPUCC_PARSE_SINGLE_WARP \
        -u GPUCC_PARSE_SERIALIZE_FUNCS \
        -u GPUCC_PARSE_SERIALIZE_BULK \
        -u GPUCC_PARSE_BULK_WORKER \
        -u GPUCC_PARSE_BULK_LIMIT \
        -u GPUCC_PARSE_DISABLE_SOLO_QUEUE \
        -u GPUCC_PARSE_DEBUG \
        -u GPUCC_PARSE_LPW \
        -u GPUCC_PARSE_GRID_BLOCKS \
        -u HSA_NO_SCRATCH_RECLAIM \
        "$@" GPUCC_TRACE=1 \
        timeout 600s "$bin" "$out/$fix.c" -o "$p.out" --profile >"$p.log" 2>&1
    local rc=$? fault=no began=no complete=no outs=no typ=-
    grep -qE 'Memory Fault|\[GPU ERROR\]' "$p.log" && fault=yes
    grep -E '^\[PARSE-JOB\] begin .* name=vaarg_discard_while ' "$p.log" >/dev/null && began=yes
    grep -Fq '[PARSE-JOB] serialized dispatch complete jobs=' "$p.log" && complete=yes
    [[ -s $p.out ]] && outs=yes
    typ=$(grep -oE 'name=vaarg_discard_while type=[0-9]+' "$p.log" | head -1 | sed 's/.*type=//')
    printf '%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\n' \
        "$tag" "$pass" "$rc" "$fault" "$began" "$complete" "$outs" "${typ:--}" >>"$summary"
    printf '%-14s pass=%s rc=%s fault=%s began=%s complete=%s out=%s type=%s\n' \
        "$tag" "$pass" "$rc" "$fault" "$began" "$complete" "$outs" "${typ:--}" \
        | tee -a "$manifest"
}

for p in $(seq 1 "$rounds"); do
    attempt baseline    discard   "$p" GPUCC_PARSE_JOB_DEBUG=1
    attempt nobuiltin   nobuiltin "$p" GPUCC_PARSE_JOB_DEBUG=1
    attempt direct-jid0 discard   "$p" GPUCC_PARSE_DIRECT_JID=0
    attempt single-worker discard "$p" GPUCC_PARSE_SINGLE_WORKER=1
    attempt single-warp   discard "$p" GPUCC_PARSE_SINGLE_WARP=1
    attempt phase1-jid0   discard "$p" GPUCC_PARSE_PHASE1_JID=0 GPUCC_PARSE_SCHED_DEBUG=1
    attempt noreclaim     discard "$p" GPUCC_PARSE_JOB_DEBUG=1 HSA_NO_SCRATCH_RECLAIM=1
    attempt lpw2          discard "$p" GPUCC_PARSE_JOB_DEBUG=1 GPUCC_PARSE_LPW=2
    attempt lpw4          discard "$p" GPUCC_PARSE_JOB_DEBUG=1 GPUCC_PARSE_LPW=4
    attempt grid3         discard "$p" GPUCC_PARSE_GRID_BLOCKS=3
done
attempt parse-debug discard 1 GPUCC_PARSE_DEBUG=1
attempt parse-debug discard 2 GPUCC_PARSE_DEBUG=1

{
    printf '\n=== per-variant faults/attempts ===\n'
    awk -F'\t' 'NR>1 {n[$1]++; if ($4=="yes") f[$1]++}
        END {for (v in n) printf "%-14s faults=%d/%d\n", v, f[v]+0, n[v]}' "$summary" | sort
    printf '\n=== job records (name/type) and sizing per faulting attempt ===\n'
    awk -F'\t' 'NR>1 && $4=="yes" {printf "%s pass=%s type=%s\n", $1, $2, $8}' "$summary"
    printf '\n=== dispatch evidence from the faulting attempts ===\n'
    grep -h -E '^\[PARSE-JOB\] begin .* name=vaarg_discard_while|private_seg_size|scratch_needed|parser sync failed|Memory Fault|\[GPU ERROR\]' \
        "$out"/*.log 2>/dev/null | sed 's/^/  /' | head -60
} | tee -a "$manifest"

chmod -R a+rX "$out"
printf '\nEvidence: %s\n' "$out"
exit 0
