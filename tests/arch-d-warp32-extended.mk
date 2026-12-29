HIPCC ?= /opt/rocm/bin/hipcc
GPU_ARCH ?= gfx900
.PHONY: arch-d-warp32-extended-test
arch-d-warp32-extended-test: build/arch-d-warp32-extended-$(GPU_ARCH)
	./build/arch-d-warp32-extended-$(GPU_ARCH)

build/arch-d-warp32-extended-$(GPU_ARCH): tests/arch_d_warp32_extended_test.cu src/gpu_arch_d_hip_compat.cuh src/gpu_arch_d_primitives.cuh tests/arch-d-warp32-extended.mk
	mkdir -p build
	$(HIPCC) --offload-arch=$(GPU_ARCH) -DGPUCC_USE_HIP -x hip -O0 -std=c++17 tests/arch_d_warp32_extended_test.cu -o $@
