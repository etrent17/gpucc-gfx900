#!/usr/bin/env bash
set -uo pipefail
unset HSA_NO_SCRATCH_RECLAIM
out=$(mktemp -d /tmp/gpucc-parser-matrix.XXXXXX)
bin=${GPUCC_BIN:-./build/gpucc-gfx900}
src=tests/c99_torture.c
test -x "$bin" && test -f "$src" || { echo "Missing compiler or fixture"; exit 2; }
run() {
 local name=$1; shift
 env -u GPUCC_PARSE_DIRECT_JID -u GPUCC_PARSE_PHASE1_JID -u GPUCC_PARSE_SCHED_DEBUG -u GPUCC_PARSE_SINGLE_WORKER -u GPUCC_PARSE_SERIALIZE_FUNCS -u GPUCC_PARSE_SERIALIZE_BULK -u GPUCC_PARSE_BULK_WORKER -u GPUCC_PARSE_BULK_LIMIT -u GPUCC_PARSE_DISABLE_SOLO_QUEUE GPUCC_PARSE_DEBUG=1 GPUCC_PARSE_SINGLE_WARP=1 GPUCC_PARSE_LPW=1 GPUCC_TRACE=1 "$@" timeout 300 "$bin" "$src" -lm -o "$out/$name.exe" --profile >"$out/$name.log" 2>&1
 local rc=$?
 printf '%s exit=%s\n' "$name" "$rc" | tee -a "$out/status.log"
 grep -E 'variant=|parser synchronization passed|GPU ERROR|PARSE-DIRECT|private_seg_size|Code=' "$out/$name.log" || true
}
git rev-parse HEAD
for jid in 0 15; do
 run "one-j$jid" GPUCC_PARSE_MAX_WORKERS=1 GPUCC_PARSE_GRID_BLOCKS=1 GPUCC_PARSE_PHASE1_JID=$jid
 run "two-j$jid" GPUCC_PARSE_MAX_WORKERS=2 GPUCC_PARSE_GRID_BLOCKS=2 GPUCC_PARSE_PHASE1_JID=$jid
done
run normal-one GPUCC_PARSE_MAX_WORKERS=1 GPUCC_PARSE_GRID_BLOCKS=1
run normal-two GPUCC_PARSE_MAX_WORKERS=2 GPUCC_PARSE_GRID_BLOCKS=2
echo "Logs: $out"
cat "$out/status.log"
