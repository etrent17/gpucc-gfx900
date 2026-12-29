HIPCC ?= /opt/rocm/bin/hipcc
GPU_ARCH ?= gfx900
.PHONY: arch-d-elf-layout-test
arch-d-elf-layout-test: build/arch-d-elf-layout-$(GPU_ARCH)
	timeout 20s ./build/arch-d-elf-layout-$(GPU_ARCH)

build/arch-d-elf-layout-$(GPU_ARCH): tests/arch_d_elf_layout_test.cu src/gpu_elf.cuh src/gpu_arch_d_hip_compat.cuh tests/arch-d-elf-layout.mk
	mkdir -p build
	$(HIPCC) --offload-arch=$(GPU_ARCH) -DGPUCC_USE_HIP -DGPUCC_ARCH_D_EXPERIMENTAL_DIVERGENCE -x hip -O0 -std=c++17 tests/arch_d_elf_layout_test.cu -o $@
