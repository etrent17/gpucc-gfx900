HIPCC ?= /opt/rocm/bin/hipcc
GPU_ARCH ?= gfx900
.PHONY: arch-d-extract-test
arch-d-extract-test: build/arch-d-extract-$(GPU_ARCH)
	timeout 20s ./build/arch-d-extract-$(GPU_ARCH)

build/arch-d-extract-$(GPU_ARCH): tests/arch_d_extract_test.cu src/gpu_arch_d_extract.cuh src/common.cuh src/gpu_runtime.cuh tests/arch-d-extract.mk
	mkdir -p build
	$(HIPCC) --offload-arch=$(GPU_ARCH) -DGPUCC_USE_HIP -x hip -O0 -std=c++17 tests/arch_d_extract_test.cu -o $@
