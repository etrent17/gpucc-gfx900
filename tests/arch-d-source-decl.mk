HIPCC ?= /opt/rocm/bin/hipcc
GPU_ARCH ?= gfx900
.PHONY: arch-d-source-decl-test
arch-d-source-decl-test: build/arch-d-source-decl-$(GPU_ARCH)
	timeout 30s ./build/arch-d-source-decl-$(GPU_ARCH)

build/arch-d-source-decl-$(GPU_ARCH): tests/arch_d_source_decl_test.cu src/gpu_decl_pass.cuh src/gpu_arch_d_hip_compat.cuh tests/arch-d-source-decl.mk
	mkdir -p build
	$(HIPCC) --offload-arch=$(GPU_ARCH) -DGPUCC_USE_HIP -DGPUCC_ARCH_D_EXPERIMENTAL_DIVERGENCE -x hip -O0 -std=c++17 tests/arch_d_source_decl_test.cu -o $@
