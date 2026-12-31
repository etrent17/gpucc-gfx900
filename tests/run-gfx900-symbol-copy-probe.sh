#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
hipcc --offload-arch=gfx900 -O0 -std=c++17 tests/gfx900-symbol-copy-probe.cu -o build/gfx900-symbol-copy-probe
./build/gfx900-symbol-copy-probe
