# Stage 4.2 diagnostic-only HIP compilation of the unmodified production Architecture D TU.
# This deliberately does not link, run, or claim a working backend.
HIPCC ?= /opt/rocm/bin/hipcc
GPU_ARCH ?= gfx900
.PHONY: arch-d-hip-compile
arch-d-hip-compile:
	mkdir -p build
	$(HIPCC) --offload-arch=$(GPU_ARCH) -DGPUCC_USE_HIP -x hip -O0 -std=c++17 -fsyntax-only src/arch_d.cu

# Compile both host and gfx900 device code into an object; do not link or execute.
.PHONY: arch-d-hip-object
arch-d-hip-object: build/arch-d-hip-$(GPU_ARCH).o

build/arch-d-hip-$(GPU_ARCH).o: src/arch_d.cu src/gpu_arch_d_hip_compat.cuh src/gpu_arch_d_primitives.cuh tests/arch-d-hip.mk
	mkdir -p build
	$(HIPCC) --offload-arch=$(GPU_ARCH) -DGPUCC_USE_HIP -x hip -O0 -std=c++17 -c src/arch_d.cu -o $@

# Separate experimental object. Never overwrite the baseline object.
# This does not link or execute Architecture D.
.PHONY: arch-d-hip-divergence-object
arch-d-hip-divergence-object: build/arch-d-hip-divergence-$(GPU_ARCH).o

build/arch-d-hip-divergence-$(GPU_ARCH).o: src/arch_d.cu src/gpu_arch_d_hip_compat.cuh src/gpu_arch_d_primitives.cuh tests/arch-d-hip.mk
	mkdir -p build
	$(HIPCC) --offload-arch=$(GPU_ARCH) -DGPUCC_USE_HIP -DGPUCC_ARCH_D_EXPERIMENTAL_DIVERGENCE -x hip -O0 -std=c++17 -c src/arch_d.cu -o $@
