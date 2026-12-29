# Standalone Stage 2 smoke build; does not alter the CUDA build.
HIPCC ?= /opt/rocm/bin/hipcc
GPU_ARCH ?= gfx900

.PHONY: hip-smoke
hip-smoke: build/hip-smoke

build/hip-smoke: tests/hip_smoke.cpp tests/hip-smoke.mk
	mkdir -p build
	$(HIPCC) --offload-arch=$(GPU_ARCH) -O2 -std=c++17 $< -o $@
