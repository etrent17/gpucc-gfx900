#!/usr/bin/env bash
set -uo pipefail
cd "$(dirname "$0")/.."

bin=${GPUCC_BIN:-./build/gpucc-gfx900}
src=tests/min_va_nocall.c
if [[ ! -x "$bin" ]]; then
    echo "Missing executable compiler: $bin" >&2
    exit 2
fi
if [[ ! -f "$src" ]]; then
    echo "Missing fixture: $src" >&2
    exit 2
fi

if ! strings "$bin" | grep -Fq '[PARSE-BC] pools:'; then
    echo "Compiler lacks GPUCC_PARSE_BC instrumentation: $bin" >&2
    echo 'Rebuild with: make hip-compiler-build HIPFLAGS="-O0 -std=c++17 -DGPUCC_PARSE_BC"' >&2
    exit 3
fi

stamp=$(date -u +%Y%m%dT%H%M%SZ)
out="logs/bc-minva-$stamp"
mkdir -p "$out"
printf 'binary=%s\nfixture=%s\n' "$bin" "$src" > "$out/manifest.txt"
git rev-parse HEAD >> "$out/manifest.txt" 2>/dev/null || true

for run in 1 2 3 4 5; do
    log="$out/run-$run.log"
    env -u GPUCC_PARSE_DIRECT_JID -u GPUCC_PARSE_PHASE1_JID \
        -u GPUCC_PARSE_SCHED_DEBUG -u GPUCC_PARSE_SINGLE_WORKER \
        -u GPUCC_PARSE_SERIALIZE_FUNCS -u GPUCC_PARSE_SERIALIZE_BULK \
        -u GPUCC_PARSE_BULK_WORKER -u GPUCC_PARSE_BULK_LIMIT \
        -u GPUCC_PARSE_DISABLE_SOLO_QUEUE \
        GPUCC_PARSE_DEBUG=1 GPUCC_PARSE_SINGLE_WARP=1 GPUCC_PARSE_LPW=1 \
        GPUCC_TRACE=1 GPUCC_PARSE_MAX_WORKERS=1 GPUCC_PARSE_GRID_BLOCKS=1 \
        GPUCC_PARSE_PHASE1_JID=0 timeout 300 "$bin" "$src" -lm \
        -o "$out/run-$run.exe" --profile >"$log" 2>&1
    rc=$?
    printf 'run=%s exit=%s log=%s\n' "$run" "$rc" "$log" | tee -a "$out/status.log"
    grep -E '\[PARSE-BC\]|\[GPU ERROR\]|HSA_STATUS|illegal memory access|Error:' "$log" || true
done

printf 'Results: %s\n' "$out"
cat "$out/status.log"
