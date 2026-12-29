HIPCC ?= /opt/rocm/bin/hipcc
GPU_ARCH ?= gfx900
.PHONY: arch-d-cu-id-test
arch-d-cu-id-test: build/arch-d-cu-id-$(GPU_ARCH)
	./build/arch-d-cu-id-$(GPU_ARCH)

build/arch-d-cu-id-$(GPU_ARCH): tests/arch_d_cu_id_test.cu src/gpu_runtime.cuh tests/arch-d-cu-id.mk
	mkdir -p build
	$(HIPCC) --offload-arch=$(GPU_ARCH) -DGPUCC_USE_HIP -x hip -O0 -std=c++17 tests/arch_d_cu_id_test.cu -o $@
