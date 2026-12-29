HIPCC ?= /opt/rocm/bin/hipcc
GPU_ARCH ?= gfx900
.PHONY: arch-d-source-parse-test
arch-d-source-parse-test: build/arch-d-source-parse-$(GPU_ARCH)
	timeout 30s ./build/arch-d-source-parse-$(GPU_ARCH)

build/arch-d-source-parse-$(GPU_ARCH): tests/arch_d_source_parse_test.cu src/gpu_func_codegen.cuh src/gpu_ir.cuh tests/arch-d-source-parse.mk
	mkdir -p build
	$(HIPCC) --offload-arch=$(GPU_ARCH) -DGPUCC_USE_HIP -DGPUCC_ARCH_D_EXPERIMENTAL_DIVERGENCE -x hip -O0 -std=c++17 tests/arch_d_source_parse_test.cu -o $@
