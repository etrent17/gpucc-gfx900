HIPCC ?= /opt/rocm/bin/hipcc
GPU_ARCH ?= gfx900
.PHONY: arch-d-warp32-divergence-test
arch-d-warp32-divergence-test: build/arch-d-warp32-divergence-$(GPU_ARCH)
	./build/arch-d-warp32-divergence-$(GPU_ARCH)

build/arch-d-warp32-divergence-$(GPU_ARCH): tests/arch_d_warp32_divergence_test.cu src/gpu_arch_d_hip_compat.cuh src/gpu_arch_d_primitives.cuh tests/arch-d-warp32-divergence.mk
	mkdir -p build
	$(HIPCC) --offload-arch=$(GPU_ARCH) -DGPUCC_USE_HIP -DGPUCC_ARCH_D_EXPERIMENTAL_DIVERGENCE -x hip -O2 -std=c++17 $< -o $@
