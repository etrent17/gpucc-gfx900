# gfx900-only HIP compiler link gate. No CUDA toolkit or nvcc required.
HIPCC ?= /opt/rocm/bin/hipcc
GPU_ARCH ?= gfx900
HIPFLAGS ?= -O0 -std=c++17
# Validated gfx900 warp32-over-wave64 implementation; required by production declarations.
HIPDEFS := -DGPUCC_USE_HIP -DGPUCC_ARCH_D_EXPERIMENTAL_DIVERGENCE
HIPOBJS := build/gfx900-hip-frontend.o build/gfx900-hip-arch-d.o build/gfx900-hip-main.o

.PHONY: hip-compiler-build
hip-compiler-build: build/gpucc-gfx900

build/gfx900-hip-frontend.o: src/frontend.cu src/compiler_api.hpp src/gpu_runtime.cuh tests/hip-compiler.mk
	mkdir -p build
	$(HIPCC) --offload-arch=$(GPU_ARCH) $(HIPDEFS) -x hip $(HIPFLAGS) -MMD -MP -c $< -o $@

build/gfx900-hip-arch-d.o: src/arch_d.cu src/compiler_api.hpp src/gpu_arch_d_hip_compat.cuh src/gpu_arch_d_primitives.cuh tests/hip-compiler.mk
	mkdir -p build
	$(HIPCC) --offload-arch=$(GPU_ARCH) $(HIPDEFS) -x hip $(HIPFLAGS) -MMD -MP -c $< -o $@

build/gfx900-hip-main.o: src/main.cu src/compiler_api.hpp src/gpu_runtime.cuh tests/hip-compiler.mk
	mkdir -p build
	$(HIPCC) --offload-arch=$(GPU_ARCH) $(HIPDEFS) -x hip $(HIPFLAGS) -MMD -MP -c $< -o $@

build/gpucc-gfx900: $(HIPOBJS)
	$(HIPCC) --offload-arch=$(GPU_ARCH) $(HIPFLAGS) $(HIPOBJS) -o $@

-include $(HIPOBJS:.o=.d)
