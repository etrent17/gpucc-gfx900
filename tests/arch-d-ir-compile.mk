HIPCC ?= /opt/rocm/bin/hipcc
GPU_ARCH ?= gfx900
.PHONY: arch-d-ir-compile-test
arch-d-ir-compile-test: build/arch-d-ir-compile-$(GPU_ARCH)
	./build/arch-d-ir-compile-$(GPU_ARCH)

build/arch-d-ir-compile-$(GPU_ARCH): tests/arch_d_ir_compile_test.cu src/gpu_ir.cuh src/gpu_types.cuh src/gpu_x86_enc.cuh tests/arch-d-ir-compile.mk
	mkdir -p build
	$(HIPCC) --offload-arch=$(GPU_ARCH) -DGPUCC_USE_HIP -DGPUCC_ARCH_D_EXPERIMENTAL_DIVERGENCE -x hip -O0 -std=c++17 tests/arch_d_ir_compile_test.cu -o $@
