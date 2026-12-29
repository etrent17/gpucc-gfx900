BACKEND ?= cuda
CC := gcc
NVCC := nvcc
GPU_ARCH ?= $(shell nvidia-smi --query-gpu=compute_cap --format=csv,noheader 2>/dev/null | head -n1 | tr -d '.' | sed 's/^/sm_/' | grep -E '^sm_[0-9]+$$' || echo sm_75)
NVCC_FLAGS := -O2 --ptxas-options=-O1 -arch=$(GPU_ARCH) -std=c++17

OBJS := build/frontend.o build/arch_abc.o build/arch_d.o build/main.o

ifeq ($(BACKEND),cuda)
all: build/gpucc build/gpucc-client
else
all:
	@echo "Full GPUCC build is not yet supported for BACKEND=$(BACKEND)" >&2; exit 1
endif

build:
	mkdir -p build

build/gpucc-client: src/gpucc_client.c | build
	$(CC) -O2 -Wall -Wextra $< -o $@

build/frontend.o: src/frontend.cu src/common.cuh src/gpu_runtime.cuh src/token_kind.cuh src/lex_dfa.cuh src/compiler_api.hpp src/gpu_preprocess.cuh src/gpu_lexer.cuh src/gpu_struct_index.cuh src/brace_kernel.cuh src/gpu_runtime.cuh | build
	$(NVCC) -O3 --ptxas-options=-O3 -arch=$(GPU_ARCH) -std=c++17 -c $< -o $@

build/arch_abc.o: src/arch_abc.cu src/common.cuh src/gpu_runtime.cuh src/token_kind.cuh src/lex_dfa.cuh src/compiler_api.hpp src/gpu_x86_enc.cuh src/gpu_types.cuh src/gpu_decl_pass.cuh src/gpu_func_codegen.cuh src/gpu_elf.cuh | build
	$(NVCC) $(NVCC_FLAGS) -c $< -o $@

build/arch_d.o: src/arch_d.cu src/common.cuh src/gpu_runtime.cuh src/token_kind.cuh src/lex_dfa.cuh src/compiler_api.hpp src/gpu_x86_enc.cuh src/gpu_types.cuh src/gpu_decl_pass.cuh src/gpu_func_codegen.cuh src/gpu_ir.cuh src/gpu_parse_lean.cuh src/gpu_elf.cuh src/host_asm_emit.hpp src/host_mini_x86_asm.hpp src/host_elf_merge.hpp | build
	$(NVCC) -O3 -Xcompiler -O3,-mavx2 --ptxas-options=-O2 -arch=$(GPU_ARCH) -std=c++17 -c $< -o $@

build/main.o: src/main.cu src/common.cuh src/gpu_runtime.cuh src/token_kind.cuh src/lex_dfa.cuh src/compiler_api.hpp src/host_vfs.hpp | build
	$(NVCC) -O3 -Xcompiler -O3,-mavx2 --ptxas-options=-O1 -arch=$(GPU_ARCH) -std=c++17 -c $< -o $@

build/gpucc: $(OBJS)
	$(NVCC) $(NVCC_FLAGS) $(OBJS) -o $@

test: all
	@echo "==> Running C99 torture suite (Arch D)..."
	./build/gpucc tests/c99_torture.c -lm -o build/test_c99_torture && ./build/test_c99_torture
	@echo "==> Running kernel features test suite..."
	./build/gpucc -D__GNUC__=13 -funsigned-char tests/kernel_features_test.c -o build/test_kernel_features && ./build/test_kernel_features
	@echo "==> Running inline asm torture suite..."
	./build/gpucc tests/asm_torture.c -o build/test_asm_torture && ./build/test_asm_torture
	@echo "==> All test suites passed!"

clean:
	rm -f build/*.o build/gpucc build/gpucc-client build/test_*

.PHONY: all test clean

.PHONY: hip-smoke runtime-test kernel-test
hip-smoke:
	$(MAKE) -f tests/hip-smoke.mk hip-smoke GPU_ARCH=$(if $(filter command line,$(origin GPU_ARCH)),$(GPU_ARCH),gfx900)
runtime-test:
	$(MAKE) -f tests/gpu-runtime.mk runtime-test BACKEND=$(BACKEND) GPU_ARCH=$(if $(filter hip,$(BACKEND)),$(if $(filter command line,$(origin GPU_ARCH)),$(GPU_ARCH),gfx900),$(GPU_ARCH))
kernel-test:
	$(MAKE) -f tests/brace-kernel.mk kernel-test BACKEND=$(BACKEND) GPU_ARCH=$(if $(filter hip,$(BACKEND)),$(if $(filter command line,$(origin GPU_ARCH)),$(GPU_ARCH),gfx900),$(GPU_ARCH))

.PHONY: runtime-extended-test
runtime-extended-test:
	$(MAKE) -f tests/gpu-runtime.mk runtime-extended-test BACKEND=$(BACKEND) GPU_ARCH=$(if $(filter hip,$(BACKEND)),$(if $(filter command line,$(origin GPU_ARCH)),$(GPU_ARCH),gfx900),$(GPU_ARCH))

.PHONY: scan-test
scan-test:
	$(MAKE) -f tests/gpu-runtime.mk scan-test BACKEND=$(BACKEND) GPU_ARCH=$(if $(filter hip,$(BACKEND)),$(if $(filter command line,$(origin GPU_ARCH)),$(GPU_ARCH),gfx900),$(GPU_ARCH))

.PHONY: group32-test
group32-test:
	$(MAKE) -f tests/gpu-runtime.mk group32-test BACKEND=$(BACKEND) GPU_ARCH=$(if $(filter hip,$(BACKEND)),$(if $(filter command line,$(origin GPU_ARCH)),$(GPU_ARCH),gfx900),$(GPU_ARCH))

.PHONY: common-test
common-test:
	$(MAKE) -f tests/gpu-runtime.mk common-test BACKEND=$(BACKEND) GPU_ARCH=$(if $(filter hip,$(BACKEND)),$(if $(filter command line,$(origin GPU_ARCH)),$(GPU_ARCH),gfx900),$(GPU_ARCH))

.PHONY: host-vfs-test
host-vfs-test:
	$(MAKE) -f tests/gpu-runtime.mk host-vfs-test BACKEND=$(BACKEND) GPU_ARCH=$(if $(filter hip,$(BACKEND)),$(if $(filter command line,$(origin GPU_ARCH)),$(GPU_ARCH),gfx900),$(GPU_ARCH))

.PHONY: preprocessor-compile-test
preprocessor-compile-test:
	$(MAKE) -f tests/gpu-runtime.mk preprocessor-compile-test BACKEND=$(BACKEND) GPU_ARCH=$(if $(filter hip,$(BACKEND)),$(if $(filter command line,$(origin GPU_ARCH)),$(GPU_ARCH),gfx900),$(GPU_ARCH))

.PHONY: preprocessor-fixture-test
preprocessor-fixture-test:
	$(MAKE) -f tests/gpu-runtime.mk preprocessor-fixture-test BACKEND=$(BACKEND) GPU_ARCH=$(if $(filter hip,$(BACKEND)),$(if $(filter command line,$(origin GPU_ARCH)),$(GPU_ARCH),gfx900),$(GPU_ARCH))

.PHONY: preprocessor-include-fixture-test
preprocessor-include-fixture-test:
	$(MAKE) -f tests/gpu-runtime.mk preprocessor-include-fixture-test BACKEND=$(BACKEND) GPU_ARCH=$(if $(filter hip,$(BACKEND)),$(if $(filter command line,$(origin GPU_ARCH)),$(GPU_ARCH),gfx900),$(GPU_ARCH))

.PHONY: preprocessor-lexical-fixture-test
preprocessor-lexical-fixture-test:
	$(MAKE) -f tests/gpu-runtime.mk preprocessor-lexical-fixture-test BACKEND=$(BACKEND) GPU_ARCH=$(if $(filter hip,$(BACKEND)),$(if $(filter command line,$(origin GPU_ARCH)),$(GPU_ARCH),gfx900),$(GPU_ARCH))

.PHONY: preprocessor-multitu-fixture-test
preprocessor-multitu-fixture-test:
	$(MAKE) -f tests/gpu-runtime.mk preprocessor-multitu-fixture-test BACKEND=$(BACKEND) GPU_ARCH=$(if $(filter hip,$(BACKEND)),$(if $(filter command line,$(origin GPU_ARCH)),$(GPU_ARCH),gfx900),$(GPU_ARCH))

.PHONY: lexer-compile-test
lexer-compile-test:
	$(MAKE) -f tests/gpu-runtime.mk lexer-compile-test BACKEND=$(BACKEND) GPU_ARCH=$(if $(filter hip,$(BACKEND)),$(if $(filter command line,$(origin GPU_ARCH)),$(GPU_ARCH),gfx900),$(GPU_ARCH))

.PHONY: lexer-fixture-test
lexer-fixture-test:
	$(MAKE) -f tests/gpu-runtime.mk lexer-fixture-test BACKEND=$(BACKEND) GPU_ARCH=$(if $(filter hip,$(BACKEND)),$(if $(filter command line,$(origin GPU_ARCH)),$(GPU_ARCH),gfx900),$(GPU_ARCH))

.PHONY: sort-test
sort-test:
	$(MAKE) -f tests/gpu-runtime.mk sort-test BACKEND=$(BACKEND) GPU_ARCH=$(if $(filter hip,$(BACKEND)),$(if $(filter command line,$(origin GPU_ARCH)),$(GPU_ARCH),gfx900),$(GPU_ARCH))

.PHONY: block-test
block-test:
	$(MAKE) -f tests/gpu-runtime.mk block-test BACKEND=$(BACKEND) GPU_ARCH=$(if $(filter hip,$(BACKEND)),$(if $(filter command line,$(origin GPU_ARCH)),$(GPU_ARCH),gfx900),$(GPU_ARCH))

.PHONY: indexer-compile-test
indexer-compile-test:
	$(MAKE) -f tests/gpu-runtime.mk indexer-compile-test BACKEND=$(BACKEND) GPU_ARCH=$(if $(filter hip,$(BACKEND)),$(if $(filter command line,$(origin GPU_ARCH)),$(GPU_ARCH),gfx900),$(GPU_ARCH))

.PHONY: indexer-fixture-test
indexer-fixture-test:
	$(MAKE) -f tests/gpu-runtime.mk indexer-fixture-test BACKEND=$(BACKEND) GPU_ARCH=$(if $(filter hip,$(BACKEND)),$(if $(filter command line,$(origin GPU_ARCH)),$(GPU_ARCH),gfx900),$(GPU_ARCH))

.PHONY: frontend-fixture-test
frontend-fixture-test:
	$(MAKE) -f tests/gpu-runtime.mk frontend-fixture-test BACKEND=$(BACKEND) GPU_ARCH=$(if $(filter hip,$(BACKEND)),$(if $(filter command line,$(origin GPU_ARCH)),$(GPU_ARCH),gfx900),$(GPU_ARCH))

.PHONY: frontend-multitu-fixture-test
frontend-multitu-fixture-test:
	$(MAKE) -f tests/gpu-runtime.mk frontend-multitu-fixture-test BACKEND=$(BACKEND) GPU_ARCH=$(if $(filter hip,$(BACKEND)),$(if $(filter command line,$(origin GPU_ARCH)),$(GPU_ARCH),gfx900),$(GPU_ARCH))
