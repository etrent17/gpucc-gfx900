HIPCC ?= /opt/rocm/bin/hipcc
GPU_ARCH ?= gfx900
.PHONY: arch-d-integrated-test
arch-d-integrated-test: build/arch-d-integrated-$(GPU_ARCH)
	timeout 30s ./build/arch-d-integrated-$(GPU_ARCH)

build/arch-d-integrated-$(GPU_ARCH): tests/arch_d_integrated_test.cu src/gpu_ir.cuh src/gpu_elf.cuh src/gpu_arch_d_hip_compat.cuh tests/arch-d-integrated.mk
	mkdir -p build
	$(HIPCC) --offload-arch=$(GPU_ARCH) -DGPUCC_USE_HIP -DGPUCC_ARCH_D_EXPERIMENTAL_DIVERGENCE -x hip -O0 -std=c++17 tests/arch_d_integrated_test.cu -o $@
