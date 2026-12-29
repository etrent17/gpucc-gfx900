HIPCC ?= /opt/rocm/bin/hipcc
GPU_ARCH ?= gfx900
CC ?= cc
.PHONY: arch-d-source-elf-test arch-d-source-elf-link-test
arch-d-source-elf-test: build/arch-d-source-elf-$(GPU_ARCH)
	timeout 30s ./build/arch-d-source-elf-$(GPU_ARCH)

build/arch-d-source-elf-$(GPU_ARCH): tests/arch_d_source_elf_test.cu src/gpu_elf.cuh src/gpu_ir.cuh tests/arch-d-source-elf.mk
	mkdir -p build
	$(HIPCC) --offload-arch=$(GPU_ARCH) -DGPUCC_USE_HIP -DGPUCC_ARCH_D_EXPERIMENTAL_DIVERGENCE -x hip -O0 -std=c++17 tests/arch_d_source_elf_test.cu -o $@

arch-d-source-elf-link-test: arch-d-source-elf-test
	$(CC) -o build/arch-d-source-host-$(GPU_ARCH) tests/arch_d_integrated_harness.c build/arch-d-source-gfx900.o
	timeout 30s ./build/arch-d-source-host-$(GPU_ARCH)
