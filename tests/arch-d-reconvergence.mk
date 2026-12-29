HIPCC ?= /opt/rocm/bin/hipcc
GPU_ARCH ?= gfx900
.PHONY: arch-d-reconvergence-test
arch-d-reconvergence-test: build/arch-d-reconvergence-$(GPU_ARCH)
	timeout 20s ./build/arch-d-reconvergence-$(GPU_ARCH)

build/arch-d-reconvergence-$(GPU_ARCH): tests/arch_d_reconvergence_test.cu src/gpu_arch_d_hip_compat.cuh src/gpu_arch_d_primitives.cuh tests/arch-d-reconvergence.mk
	mkdir -p build
	$(HIPCC) --offload-arch=$(GPU_ARCH) -DGPUCC_USE_HIP -DGPUCC_ARCH_D_EXPERIMENTAL_DIVERGENCE -x hip -O0 -std=c++17 tests/arch_d_reconvergence_test.cu -o $@
