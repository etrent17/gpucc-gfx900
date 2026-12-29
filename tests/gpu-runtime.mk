BACKEND ?= cuda
HIPCC ?= /opt/rocm/bin/hipcc
NVCC ?= nvcc
ifeq ($(BACKEND),hip)
GPU_ARCH ?= gfx900
RUNTIME_FLAGS = --offload-arch=$(GPU_ARCH) -DGPUCC_USE_HIP -x hip
RUNTIME_CC = $(HIPCC)
else ifeq ($(BACKEND),cuda)
GPU_ARCH ?= sm_75
RUNTIME_FLAGS = -arch=$(GPU_ARCH)
RUNTIME_CC = $(NVCC)
else
$(error Unsupported BACKEND=$(BACKEND))
endif
.PHONY: runtime-test
runtime-test: build/runtime-test-$(BACKEND)-$(GPU_ARCH)
build/runtime-test-$(BACKEND)-$(GPU_ARCH): tests/gpu_runtime_test.cu src/gpu_runtime.cuh tests/gpu-runtime.mk
	mkdir -p build
	$(RUNTIME_CC) $(RUNTIME_FLAGS) -O2 -std=c++17 $< -o $@

.PHONY: runtime-extended-test
runtime-extended-test: build/runtime-extended-test-$(BACKEND)-$(GPU_ARCH)
build/runtime-extended-test-$(BACKEND)-$(GPU_ARCH): tests/gpu_runtime_extended_test.cu src/gpu_runtime.cuh tests/gpu-runtime.mk
	mkdir -p build
	$(RUNTIME_CC) $(RUNTIME_FLAGS) -O2 -std=c++17 $< -o $@
