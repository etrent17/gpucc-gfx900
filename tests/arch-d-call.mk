HIPCC ?= /opt/rocm/bin/hipcc
GPU_ARCH ?= gfx900
CC ?= cc
.PHONY: arch-d-call-test arch-d-call-link-test
arch-d-call-test: build/arch-d-call-$(GPU_ARCH)
	timeout 30s ./build/arch-d-call-$(GPU_ARCH)

build/arch-d-call-$(GPU_ARCH): tests/arch_d_call_test.cu src/gpu_elf.cuh src/gpu_ir.cuh tests/arch-d-call.mk
	mkdir -p build
	$(HIPCC) --offload-arch=$(GPU_ARCH) -DGPUCC_USE_HIP -DGPUCC_ARCH_D_EXPERIMENTAL_DIVERGENCE -x hip -O0 -std=c++17 tests/arch_d_call_test.cu -o $@

arch-d-call-link-test: arch-d-call-test
	$(CC) -o build/arch-d-call-host-$(GPU_ARCH) tests/arch_d_integrated_harness.c build/arch-d-call-gfx900.o
	timeout 30s ./build/arch-d-call-host-$(GPU_ARCH)
