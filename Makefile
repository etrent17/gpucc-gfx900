.DEFAULT_GOAL := all
BACKEND := hip
GPU_ARCH ?= gfx900
CC := gcc

ifneq ($(BACKEND),hip)
$(error This fork supports only BACKEND=hip)
endif
ifneq ($(GPU_ARCH),gfx900)
$(error This fork supports only GPU_ARCH=gfx900)
endif

all: hip-compiler-build build/gpucc-client

include tests/hip-compiler.mk

build/gpucc-client: src/gpucc_client.c
	mkdir -p build
	$(CC) -O2 -Wall -Wextra $< -o $@

test: all
	@echo "==> Running C99 torture suite (Arch D)..."
	./build/gpucc-gfx900 tests/c99_torture.c -lm -o build/test_c99_torture && ./build/test_c99_torture
	@echo "==> Running kernel features test suite..."
	./build/gpucc-gfx900 -D__GNUC__=13 -funsigned-char tests/kernel_features_test.c -o build/test_kernel_features && ./build/test_kernel_features
	@echo "==> Running inline asm torture suite..."
	./build/gpucc-gfx900 tests/asm_torture.c -o build/test_asm_torture && ./build/test_asm_torture
	@echo "==> All test suites passed!"

clean:
	rm -f build/*.o build/*.d build/gpucc build/gpucc-gfx900 build/gpucc-client build/test_*

.PHONY: all test clean

.PHONY: hip-smoke runtime-test kernel-test
hip-smoke:
	$(MAKE) -f tests/hip-smoke.mk hip-smoke GPU_ARCH=$(GPU_ARCH)
runtime-test:
	$(MAKE) -f tests/gpu-runtime.mk runtime-test BACKEND=$(BACKEND) GPU_ARCH=$(GPU_ARCH)
kernel-test:
	$(MAKE) -f tests/brace-kernel.mk kernel-test BACKEND=$(BACKEND) GPU_ARCH=$(GPU_ARCH)

.PHONY: runtime-extended-test
runtime-extended-test:
	$(MAKE) -f tests/gpu-runtime.mk runtime-extended-test BACKEND=$(BACKEND) GPU_ARCH=$(GPU_ARCH)

.PHONY: cold-start-exit-test
cold-start-exit-test: hip-compiler-build
	GPUCC=./build/gpucc-gfx900 bash tests/cold-start-exit-test.sh

.PHONY: scan-test
scan-test:
	$(MAKE) -f tests/gpu-runtime.mk scan-test BACKEND=$(BACKEND) GPU_ARCH=$(GPU_ARCH)

.PHONY: group32-test
group32-test:
	$(MAKE) -f tests/gpu-runtime.mk group32-test BACKEND=$(BACKEND) GPU_ARCH=$(GPU_ARCH)

.PHONY: common-test
common-test:
	$(MAKE) -f tests/gpu-runtime.mk common-test BACKEND=$(BACKEND) GPU_ARCH=$(GPU_ARCH)

.PHONY: host-vfs-test
host-vfs-test:
	$(MAKE) -f tests/gpu-runtime.mk host-vfs-test BACKEND=$(BACKEND) GPU_ARCH=$(GPU_ARCH)

.PHONY: preprocessor-compile-test
preprocessor-compile-test:
	$(MAKE) -f tests/gpu-runtime.mk preprocessor-compile-test BACKEND=$(BACKEND) GPU_ARCH=$(GPU_ARCH)

.PHONY: preprocessor-fixture-test
preprocessor-fixture-test:
	$(MAKE) -f tests/gpu-runtime.mk preprocessor-fixture-test BACKEND=$(BACKEND) GPU_ARCH=$(GPU_ARCH)

.PHONY: preprocessor-include-fixture-test
preprocessor-include-fixture-test:
	$(MAKE) -f tests/gpu-runtime.mk preprocessor-include-fixture-test BACKEND=$(BACKEND) GPU_ARCH=$(GPU_ARCH)

.PHONY: preprocessor-lexical-fixture-test
preprocessor-lexical-fixture-test:
	$(MAKE) -f tests/gpu-runtime.mk preprocessor-lexical-fixture-test BACKEND=$(BACKEND) GPU_ARCH=$(GPU_ARCH)

.PHONY: preprocessor-multitu-fixture-test
preprocessor-multitu-fixture-test:
	$(MAKE) -f tests/gpu-runtime.mk preprocessor-multitu-fixture-test BACKEND=$(BACKEND) GPU_ARCH=$(GPU_ARCH)

.PHONY: lexer-compile-test
lexer-compile-test:
	$(MAKE) -f tests/gpu-runtime.mk lexer-compile-test BACKEND=$(BACKEND) GPU_ARCH=$(GPU_ARCH)

.PHONY: lexer-fixture-test
lexer-fixture-test:
	$(MAKE) -f tests/gpu-runtime.mk lexer-fixture-test BACKEND=$(BACKEND) GPU_ARCH=$(GPU_ARCH)

.PHONY: sort-test
sort-test:
	$(MAKE) -f tests/gpu-runtime.mk sort-test BACKEND=$(BACKEND) GPU_ARCH=$(GPU_ARCH)

.PHONY: block-test
block-test:
	$(MAKE) -f tests/gpu-runtime.mk block-test BACKEND=$(BACKEND) GPU_ARCH=$(GPU_ARCH)

.PHONY: indexer-compile-test
indexer-compile-test:
	$(MAKE) -f tests/gpu-runtime.mk indexer-compile-test BACKEND=$(BACKEND) GPU_ARCH=$(GPU_ARCH)

.PHONY: indexer-fixture-test
indexer-fixture-test:
	$(MAKE) -f tests/gpu-runtime.mk indexer-fixture-test BACKEND=$(BACKEND) GPU_ARCH=$(GPU_ARCH)

.PHONY: frontend-fixture-test
frontend-fixture-test:
	$(MAKE) -f tests/gpu-runtime.mk frontend-fixture-test BACKEND=$(BACKEND) GPU_ARCH=$(GPU_ARCH)

.PHONY: frontend-multitu-fixture-test
frontend-multitu-fixture-test:
	$(MAKE) -f tests/gpu-runtime.mk frontend-multitu-fixture-test BACKEND=$(BACKEND) GPU_ARCH=$(GPU_ARCH)

.PHONY: arch-d-warp32-divergence-test arch-d-warp32-extended-test
arch-d-warp32-divergence-test:
	$(MAKE) -f tests/arch-d-warp32-divergence.mk $@ GPU_ARCH=$(GPU_ARCH)
arch-d-warp32-extended-test:
	$(MAKE) -f tests/arch-d-warp32-extended.mk $@ GPU_ARCH=$(GPU_ARCH) HIPCC="$(HIPCC) -DGPUCC_ARCH_D_EXPERIMENTAL_DIVERGENCE"
