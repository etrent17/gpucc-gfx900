#!/usr/bin/env bash
set -uo pipefail
cd "$(dirname "$0")/.."

bin=${GPUCC_BIN:-./build/gpucc-gfx900}
src=tests/min_va_parallel.c
if [[ ! -x "$bin" ]]; then echo "Missing executable compiler: $bin" >&2; exit 2; fi
if [[ ! -f "$src" ]]; then echo "Missing fixture: $src" >&2; exit 2; fi

out="logs/min-va-parallel-phase1-jid0-20x-$(date -u +%Y%m%dT%H%M%SZ)"
mkdir -p "$out"
printf 'binary=%s\nfixture=%s\n' "$bin" "$src" > "$out/manifest.txt"
fail=0

for run in $(seq 1 20); do
    log="$out/run-$run.log"
    env -u GPUCC_PARSE_DIRECT_JID -u GPUCC_PARSE_SCHED_DEBUG \
        -u GPUCC_PARSE_SINGLE_WORKER -u GPUCC_PARSE_SERIALIZE_FUNCS \
        -u GPUCC_PARSE_SERIALIZE_BULK -u GPUCC_PARSE_BULK_WORKER \
        -u GPUCC_PARSE_BULK_LIMIT -u GPUCC_PARSE_DISABLE_SOLO_QUEUE \
        GPUCC_PARSE_DEBUG=1 GPUCC_PARSE_SINGLE_WARP=1 GPUCC_PARSE_LPW=1 \
        GPUCC_TRACE=1 GPUCC_PARSE_MAX_WORKERS=2 GPUCC_PARSE_GRID_BLOCKS=2 \
        GPUCC_PARSE_PHASE1_JID=0 timeout 300 "$bin" "$src" -lm \
        -o "$out/run-$run.exe" --profile >"$log" 2>&1
    rc=$?
    coverage=NO
    if grep -qE 'par_funcs=[1-9][0-9]*' "$log"; then coverage=YES; fi
    if [[ "$rc" -ne 0 ]]; then fail=1; fi
    printf 'run=%s exit=%s parallel_functions=%s log=%s\n' "$run" "$rc" "$coverage" "$log" | tee -a "$out/status.log"
    grep -E '\[PARSE-BC\]|variant=|parser synchronization passed|GPU ERROR|PARSE-DIRECT|private_seg_size|Code=' "$log" || true
done
printf 'Results: %s\n' "$out"
cat "$out/status.log"
exit "$fail"
