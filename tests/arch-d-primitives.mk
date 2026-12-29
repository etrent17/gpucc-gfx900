HIPCC ?= /opt/rocm/bin/hipcc
GPU_ARCH ?= gfx900
.PHONY: arch-d-primitives-test
arch-d-primitives-test: build/arch-d-primitives-$(GPU_ARCH)
	timeout 20s ./build/arch-d-primitives-$(GPU_ARCH)

build/arch-d-primitives-$(GPU_ARCH): tests/arch_d_primitives_test.cu src/gpu_arch_d_primitives.cuh src/gpu_runtime.cuh tests/arch-d-primitives.mk
	mkdir -p build
	$(HIPCC) --offload-arch=$(GPU_ARCH) -DGPUCC_USE_HIP -x hip -O0 -std=c++17 tests/arch_d_primitives_test.cu -o $@
