HIPCC ?= /opt/rocm/bin/hipcc
GPU_ARCH ?= gfx900
CC ?= cc
.PHONY: arch-d-arithmetic-test arch-d-arithmetic-link-test
arch-d-arithmetic-test: build/arch-d-arithmetic-$(GPU_ARCH)
	timeout 30s ./build/arch-d-arithmetic-$(GPU_ARCH)

build/arch-d-arithmetic-$(GPU_ARCH): tests/arch_d_arithmetic_test.cu src/gpu_elf.cuh src/gpu_ir.cuh tests/arch-d-arithmetic.mk
	mkdir -p build
	$(HIPCC) --offload-arch=$(GPU_ARCH) -DGPUCC_USE_HIP -DGPUCC_ARCH_D_EXPERIMENTAL_DIVERGENCE -x hip -O0 -std=c++17 tests/arch_d_arithmetic_test.cu -o $@

arch-d-arithmetic-link-test: arch-d-arithmetic-test
	$(CC) -o build/arch-d-arithmetic-host-$(GPU_ARCH) tests/arch_d_integrated_harness.c build/arch-d-arithmetic-gfx900.o
	timeout 30s ./build/arch-d-arithmetic-host-$(GPU_ARCH)
