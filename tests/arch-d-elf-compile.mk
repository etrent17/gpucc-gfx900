HIPCC ?= /opt/rocm/bin/hipcc
GPU_ARCH ?= gfx900
.PHONY: arch-d-elf-compile-test
arch-d-elf-compile-test: build/arch-d-elf-compile-$(GPU_ARCH)
	./build/arch-d-elf-compile-$(GPU_ARCH)

build/arch-d-elf-compile-$(GPU_ARCH): tests/arch_d_elf_compile_test.cu src/gpu_elf.cuh src/gpu_ir.cuh src/gpu_types.cuh tests/arch-d-elf-compile.mk
	mkdir -p build
	$(HIPCC) --offload-arch=$(GPU_ARCH) -DGPUCC_USE_HIP -DGPUCC_ARCH_D_EXPERIMENTAL_DIVERGENCE -x hip -O0 -std=c++17 tests/arch_d_elf_compile_test.cu -o $@
