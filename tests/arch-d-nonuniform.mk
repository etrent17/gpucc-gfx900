HIPCC ?= /opt/rocm/bin/hipcc
GPU_ARCH ?= gfx900
.PHONY: arch-d-nonuniform-test
arch-d-nonuniform-test: build/arch-d-nonuniform-$(GPU_ARCH)
	./build/arch-d-nonuniform-$(GPU_ARCH)

build/arch-d-nonuniform-$(GPU_ARCH): tests/arch_d_nonuniform_test.cu src/gpu_arch_d_hip_compat.cuh src/gpu_arch_d_primitives.cuh tests/arch-d-nonuniform.mk
	mkdir -p build
	$(HIPCC) --offload-arch=$(GPU_ARCH) -DGPUCC_USE_HIP -x hip -O0 -std=c++17 tests/arch_d_nonuniform_test.cu -o $@
