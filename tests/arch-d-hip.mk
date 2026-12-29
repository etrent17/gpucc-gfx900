# Stage 4.2 diagnostic-only HIP compilation of the unmodified production Architecture D TU.
# This deliberately does not link, run, or claim a working backend.
HIPCC ?= /opt/rocm/bin/hipcc
GPU_ARCH ?= gfx900
.PHONY: arch-d-hip-compile
arch-d-hip-compile:
	mkdir -p build
	$(HIPCC) --offload-arch=$(GPU_ARCH) -DGPUCC_USE_HIP -x hip -O0 -std=c++17 -fsyntax-only src/arch_d.cu
