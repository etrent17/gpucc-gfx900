HIPCC ?= /opt/rocm/bin/hipcc
GPU_ARCH ?= gfx900
CC ?= cc
.PHONY: arch-d-reloc-test arch-d-reloc-link-test
arch-d-reloc-test: build/arch-d-reloc-$(GPU_ARCH)
	timeout 30s ./build/arch-d-reloc-$(GPU_ARCH)

build/arch-d-reloc-$(GPU_ARCH): tests/arch_d_reloc_test.cu src/gpu_ir.cuh src/gpu_elf.cuh src/gpu_arch_d_hip_compat.cuh tests/arch-d-reloc.mk
	mkdir -p build
	$(HIPCC) --offload-arch=$(GPU_ARCH) -DGPUCC_USE_HIP -DGPUCC_ARCH_D_EXPERIMENTAL_DIVERGENCE -x hip -O0 -std=c++17 tests/arch_d_reloc_test.cu -o $@

arch-d-reloc-link-test: arch-d-reloc-test
	$(CC) -o build/arch-d-reloc-host-$(GPU_ARCH) tests/arch_d_reloc_harness.c build/arch-d-reloc-gfx900.o
	timeout 30s ./build/arch-d-reloc-host-$(GPU_ARCH)
