# gfx900-only HIP compiler link gate. No CUDA toolkit or nvcc required.
HIPCC ?= /opt/rocm/bin/hipcc
GPU_ARCH ?= gfx900
HIPFLAGS ?= -O0 -std=c++17
HIPDEFS := -DGPUCC_USE_HIP
HIPOBJS := build/hip-frontend.o build/hip-arch-d.o build/hip-main.o

.PHONY: hip-compiler-build
hip-compiler-build: build/gpucc-gfx900

build/hip-frontend.o: src/frontend.cu src/compiler_api.hpp src/gpu_runtime.cuh
	mkdir -p build
	$(HIPCC) --offload-arch=$(GPU_ARCH) $(HIPDEFS) -x hip $(HIPFLAGS) -c $< -o $@

build/hip-arch-d.o: src/arch_d.cu src/compiler_api.hpp src/gpu_arch_d_hip_compat.cuh src/gpu_arch_d_primitives.cuh
	mkdir -p build
	$(HIPCC) --offload-arch=$(GPU_ARCH) $(HIPDEFS) -x hip $(HIPFLAGS) -c $< -o $@

build/hip-main.o: src/main.cu src/compiler_api.hpp src/gpu_runtime.cuh
	mkdir -p build
	$(HIPCC) --offload-arch=$(GPU_ARCH) $(HIPDEFS) -x hip $(HIPFLAGS) -c $< -o $@

build/gpucc-gfx900: $(HIPOBJS)
	$(HIPCC) --offload-arch=$(GPU_ARCH) $(HIPFLAGS) $(HIPOBJS) -o $@
