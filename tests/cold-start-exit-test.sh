#!/usr/bin/env bash
set -euo pipefail

GPUCC=${GPUCC:-./build/gpucc-gfx900}
GPUCC=$(realpath "$GPUCC")
LOG_DIR=${LOG_DIR:-./build/cold-start-exit-logs}
mkdir -p "$LOG_DIR"
tmp=$(mktemp -d)
trap 'rm -rf "$tmp"' EXIT

cat >"$tmp/ok.c" <<'EOF'
int main(void) { return 0; }
EOF
cat >"$tmp/bad.c" <<'EOF'
int main(void) { return 0;
EOF

expect_rc() {
    local want=$1 label=$2; shift 2
    local got=0
    "$@" >"$LOG_DIR/$label.log" 2>&1 || got=$?
    if [[ $got -ne $want ]]; then
        cat "$LOG_DIR/$label.log" >&2
        echo "$label: expected exit $want, got $got" >&2
        exit 1
    fi
    echo "$label expected=$want actual=$got log=$LOG_DIR/$label.log"
}

expect_rc 0 valid "$GPUCC" -c "$tmp/ok.c" -o "$tmp/ok.o"
if [[ ! -s "$tmp/ok.o" ]]; then
    echo "valid object check failed: expected nonempty $tmp/ok.o" >&2
    ls -l "$tmp/ok.o" >&2 || true
    exit 1
fi
if ! readelf -h "$tmp/ok.o" >"$LOG_DIR/valid-readelf.log" 2>&1; then
    echo "valid object check failed: readelf rejected $tmp/ok.o" >&2
    cat "$LOG_DIR/valid-readelf.log" >&2
    exit 1
fi
if ! cc "$tmp/ok.o" -o "$tmp/ok.exe" >"$LOG_DIR/valid-link.log" 2>&1; then
    echo "valid object check failed: system linker rejected $tmp/ok.o" >&2
    cat "$LOG_DIR/valid-link.log" >&2
    exit 1
fi
if ! "$tmp/ok.exe" >"$LOG_DIR/valid-run.log" 2>&1; then
    echo "valid object check failed: linked executable did not run successfully" >&2
    cat "$LOG_DIR/valid-run.log" >&2
    exit 1
fi
echo "valid object=fresh usable=yes"

# A stale sentinel must be removed before the failing compile starts.
printf 'STALE OBJECT SENTINEL\n' >"$tmp/bad.o"
expect_rc 1 invalid "$GPUCC" -c "$tmp/bad.c" -o "$tmp/bad.o"
if [[ -e "$tmp/bad.o" ]]; then
    echo "invalid: output survived failed compile" >&2
    exit 1
fi
echo "invalid object=freshness-check=absent"

printf 'STALE OBJECT SENTINEL\n' >"$tmp/injected.o"
expect_rc 1 injected_gpu env GPUCC_TEST_INJECT_GPU_FAILURE=1 \
    "$GPUCC" -c "$tmp/ok.c" -o "$tmp/injected.o"
if [[ -e "$tmp/injected.o" ]]; then
    echo "injected_gpu: output survived failed compile" >&2
    exit 1
fi
echo "injected_gpu object=freshness-check=absent"

printf 'STALE OBJECT SENTINEL\n' >"$tmp/partial.o"
expect_rc 1 partial_write env GPUCC_TEST_INJECT_PARTIAL_WRITE_FAILURE=1 \
    "$GPUCC" -c "$tmp/ok.c" -o "$tmp/partial.o"
if [[ -e "$tmp/partial.o" ]]; then
    echo "partial_write: partial object survived failed write" >&2
    ls -l "$tmp/partial.o" >&2 || true
    exit 1
fi
echo "partial_write object=freshness-check=absent"
