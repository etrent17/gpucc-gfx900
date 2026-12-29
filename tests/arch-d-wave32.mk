HIPCC ?= /opt/rocm/bin/hipcc
GPU_ARCH ?= gfx900
.PHONY: arch-d-wave32-test
arch-d-wave32-test: build/arch-d-wave32-$(GPU_ARCH)
	./build/arch-d-wave32-$(GPU_ARCH)

build/arch-d-wave32-$(GPU_ARCH): tests/arch_d_wave32_test.cu src/gpu_runtime.cuh tests/arch-d-wave32.mk
	mkdir -p build
	$(HIPCC) --offload-arch=$(GPU_ARCH) -DGPUCC_USE_HIP -x hip -O0 -std=c++17 tests/arch_d_wave32_test.cu -o $@
