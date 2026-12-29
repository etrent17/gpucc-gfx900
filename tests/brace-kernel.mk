# Build the shared production brace kernel.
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
build/brace-test-$(BACKEND)-$(GPU_ARCH): tests/brace_kernel_test.cu src/token_kind.cuh src/brace_kernel.cuh src/gpu_runtime.cuh tests/brace-kernel.mk
	mkdir -p build
	$(CC_GPU) $(FLAGS) -O2 -std=c++17 $< -o $@
