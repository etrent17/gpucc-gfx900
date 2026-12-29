HIPCC ?= /opt/rocm/bin/hipcc
GPU_ARCH ?= gfx900
CC ?= cc
.PHONY: arch-d-local-test arch-d-local-link-test
arch-d-local-test: build/arch-d-local-$(GPU_ARCH)
	timeout 30s ./build/arch-d-local-$(GPU_ARCH)

build/arch-d-local-$(GPU_ARCH): tests/arch_d_local_test.cu src/gpu_elf.cuh src/gpu_ir.cuh tests/arch-d-local.mk
	mkdir -p build
	$(HIPCC) --offload-arch=$(GPU_ARCH) -DGPUCC_USE_HIP -DGPUCC_ARCH_D_EXPERIMENTAL_DIVERGENCE -x hip -O0 -std=c++17 tests/arch_d_local_test.cu -o $@

arch-d-local-link-test: arch-d-local-test
	$(CC) -o build/arch-d-local-host-$(GPU_ARCH) tests/arch_d_integrated_harness.c build/arch-d-local-gfx900.o
	timeout 30s ./build/arch-d-local-host-$(GPU_ARCH)
