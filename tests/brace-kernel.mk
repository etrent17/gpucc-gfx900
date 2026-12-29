# Build a focused test from the actual repository kernel and token enum.
# Extraction is temporary until shared headers are split for HIP.
BACKEND ?= hip
HIPCC ?= /opt/rocm/bin/hipcc
NVCC ?= nvcc
ifeq ($(BACKEND),hip)
GPU_ARCH ?= gfx900
CC_GPU = $(HIPCC)
FLAGS = -x hip --offload-arch=$(GPU_ARCH) -DGPUCC_USE_HIP
else ifeq ($(BACKEND),cuda)
GPU_ARCH ?= sm_75
CC_GPU = $(NVCC)
FLAGS = -arch=$(GPU_ARCH)
else
$(error Unsupported BACKEND=$(BACKEND))
endif
.PHONY: kernel-test
kernel-test: build/brace-test-$(BACKEND)-$(GPU_ARCH)
build/brace-test-$(BACKEND)-$(GPU_ARCH): tests/brace_kernel_test.cu tests/extract_brace_kernel.py src/common.cuh src/gpu_struct_index.cuh src/gpu_runtime.cuh tests/brace-kernel.mk
	mkdir -p build
	python3 tests/extract_brace_kernel.py > build/brace_kernel_generated.cuh.tmp
	mv build/brace_kernel_generated.cuh.tmp build/brace_kernel_generated.cuh
	$(CC_GPU) $(FLAGS) -Ibuild -O2 -std=c++17 $< -o $@
