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

.PHONY: scan-test
scan-test: build/scan-test-$(BACKEND)-$(GPU_ARCH)
build/scan-test-$(BACKEND)-$(GPU_ARCH): tests/gpu_scan_test.cu src/gpu_scan.cuh src/lex_dfa.cuh src/gpu_runtime.cuh tests/gpu-runtime.mk
	mkdir -p build
	$(RUNTIME_CC) $(RUNTIME_FLAGS) -O2 -std=c++17 $< -o $@

.PHONY: group32-test
group32-test: build/group32-test-$(BACKEND)-$(GPU_ARCH)
build/group32-test-$(BACKEND)-$(GPU_ARCH): tests/gpu_group32_test.cu src/gpu_group32.cuh src/gpu_runtime.cuh tests/gpu-runtime.mk
	mkdir -p build
	$(RUNTIME_CC) $(RUNTIME_FLAGS) -O2 -std=c++17 $< -o $@

.PHONY: common-test
common-test: build/common-test-$(BACKEND)-$(GPU_ARCH)
build/common-test-$(BACKEND)-$(GPU_ARCH): tests/gpu_common_test.cu src/common.cuh src/gpu_runtime.cuh src/token_kind.cuh src/lex_dfa.cuh tests/gpu-runtime.mk
	mkdir -p build
	$(RUNTIME_CC) $(RUNTIME_FLAGS) -O2 -std=c++17 $< -o $@

.PHONY: host-vfs-test
host-vfs-test: build/host-vfs-test-$(BACKEND)-$(GPU_ARCH)
build/host-vfs-test-$(BACKEND)-$(GPU_ARCH): tests/gpu_host_vfs_test.cu src/host_vfs.hpp src/common.cuh src/gpu_runtime.cuh tests/gpu-runtime.mk
	mkdir -p build
	$(RUNTIME_CC) $(RUNTIME_FLAGS) -O2 -std=c++17 $< -o $@

.PHONY: preprocessor-compile-test
preprocessor-compile-test: build/preprocessor-compile-test-$(BACKEND)-$(GPU_ARCH)
build/preprocessor-compile-test-$(BACKEND)-$(GPU_ARCH): tests/gpu_preprocessor_compile_test.cu src/gpu_preprocess.cuh src/gpu_scan.cuh src/common.cuh src/gpu_runtime.cuh tests/gpu-runtime.mk
	mkdir -p build
	$(RUNTIME_CC) $(RUNTIME_FLAGS) -O0 -std=c++17 $< -o $@

.PHONY: preprocessor-fixture-test
preprocessor-fixture-test: build/preprocessor-fixture-test-$(BACKEND)-$(GPU_ARCH)
build/preprocessor-fixture-test-$(BACKEND)-$(GPU_ARCH): tests/gpu_preprocessor_fixture_test.cu src/gpu_preprocess.cuh src/host_vfs.hpp src/gpu_scan.cuh src/gpu_group32.cuh src/common.cuh src/gpu_runtime.cuh tests/gpu-runtime.mk
	mkdir -p build
	$(RUNTIME_CC) $(RUNTIME_FLAGS) -O0 -std=c++17 $< -o $@

.PHONY: preprocessor-include-fixture-test
preprocessor-include-fixture-test: build/preprocessor-include-fixture-test-$(BACKEND)-$(GPU_ARCH)
build/preprocessor-include-fixture-test-$(BACKEND)-$(GPU_ARCH): tests/gpu_preprocessor_include_fixture_test.cu src/gpu_preprocess.cuh src/host_vfs.hpp src/gpu_scan.cuh src/gpu_group32.cuh src/common.cuh src/gpu_runtime.cuh tests/gpu-runtime.mk
	mkdir -p build
	$(RUNTIME_CC) $(RUNTIME_FLAGS) -O0 -std=c++17 $< -o $@

.PHONY: preprocessor-lexical-fixture-test
preprocessor-lexical-fixture-test: build/preprocessor-lexical-fixture-test-$(BACKEND)-$(GPU_ARCH)
build/preprocessor-lexical-fixture-test-$(BACKEND)-$(GPU_ARCH): tests/gpu_preprocessor_lexical_fixture_test.cu src/gpu_preprocess.cuh src/host_vfs.hpp src/gpu_scan.cuh src/gpu_group32.cuh src/common.cuh src/gpu_runtime.cuh tests/gpu-runtime.mk
	mkdir -p build
	$(RUNTIME_CC) $(RUNTIME_FLAGS) -O0 -std=c++17 $< -o $@

.PHONY: preprocessor-multitu-fixture-test
preprocessor-multitu-fixture-test: build/preprocessor-multitu-fixture-test-$(BACKEND)-$(GPU_ARCH)
build/preprocessor-multitu-fixture-test-$(BACKEND)-$(GPU_ARCH): tests/gpu_preprocessor_multitu_fixture_test.cu src/gpu_preprocess.cuh src/host_vfs.hpp src/gpu_scan.cuh src/gpu_group32.cuh src/common.cuh src/gpu_runtime.cuh tests/gpu-runtime.mk
	mkdir -p build
	$(RUNTIME_CC) $(RUNTIME_FLAGS) -O0 -std=c++17 $< -o $@

.PHONY: lexer-compile-test
lexer-compile-test: build/lexer-compile-test-$(BACKEND)-$(GPU_ARCH)
build/lexer-compile-test-$(BACKEND)-$(GPU_ARCH): tests/gpu_lexer_compile_test.cu src/gpu_lexer.cuh src/gpu_scan.cuh src/common.cuh src/gpu_runtime.cuh tests/gpu-runtime.mk
	mkdir -p build
	$(RUNTIME_CC) $(RUNTIME_FLAGS) -O0 -std=c++17 $< -o $@

.PHONY: lexer-fixture-test
lexer-fixture-test: build/lexer-fixture-test-$(BACKEND)-$(GPU_ARCH)
build/lexer-fixture-test-$(BACKEND)-$(GPU_ARCH): tests/gpu_lexer_fixture_test.cu src/gpu_lexer.cuh src/gpu_scan.cuh src/common.cuh src/token_kind.cuh src/lex_dfa.cuh src/gpu_runtime.cuh tests/gpu-runtime.mk
	mkdir -p build
	$(RUNTIME_CC) $(RUNTIME_FLAGS) -O0 -std=c++17 $< -o $@

.PHONY: sort-test
sort-test: build/sort-test-$(BACKEND)-$(GPU_ARCH)
build/sort-test-$(BACKEND)-$(GPU_ARCH): tests/gpu_sort_test.cu src/gpu_sort.cuh src/gpu_runtime.cuh tests/gpu-runtime.mk
	mkdir -p build
	$(RUNTIME_CC) $(RUNTIME_FLAGS) -O0 -std=c++17 $< -o $@

.PHONY: block-test
block-test: build/block-test-$(BACKEND)-$(GPU_ARCH)
build/block-test-$(BACKEND)-$(GPU_ARCH): tests/gpu_block_test.cu src/gpu_block.cuh src/gpu_runtime.cuh tests/gpu-runtime.mk
	mkdir -p build
	$(RUNTIME_CC) $(RUNTIME_FLAGS) -O0 -std=c++17 $< -o $@

.PHONY: indexer-compile-test
indexer-compile-test: build/indexer-compile-test-$(BACKEND)-$(GPU_ARCH)
build/indexer-compile-test-$(BACKEND)-$(GPU_ARCH): tests/gpu_indexer_compile_test.cu src/gpu_struct_index.cuh src/gpu_block.cuh src/gpu_sort.cuh src/gpu_scan.cuh tests/gpu-runtime.mk
	mkdir -p build
	$(RUNTIME_CC) $(RUNTIME_FLAGS) -O0 -std=c++17 $< -o $@

.PHONY: indexer-fixture-test
indexer-fixture-test: build/indexer-fixture-test-$(BACKEND)-$(GPU_ARCH)
build/indexer-fixture-test-$(BACKEND)-$(GPU_ARCH): tests/gpu_indexer_fixture_test.cu src/gpu_struct_index.cuh src/gpu_lexer.cuh src/gpu_block.cuh src/gpu_sort.cuh src/gpu_scan.cuh tests/gpu-runtime.mk
	mkdir -p build
	$(RUNTIME_CC) $(RUNTIME_FLAGS) -O0 -std=c++17 $< -o $@

.PHONY: frontend-fixture-test
frontend-fixture-test: build/frontend-fixture-test-$(BACKEND)-$(GPU_ARCH)
build/frontend-fixture-test-$(BACKEND)-$(GPU_ARCH): tests/gpu_frontend_fixture_test.cu src/host_vfs.hpp src/gpu_preprocess.cuh src/gpu_lexer.cuh src/gpu_struct_index.cuh src/gpu_runtime.cuh tests/gpu-runtime.mk
	mkdir -p build
	$(RUNTIME_CC) $(RUNTIME_FLAGS) -O0 -std=c++17 $< -o $@

.PHONY: frontend-multitu-fixture-test
frontend-multitu-fixture-test: build/frontend-multitu-fixture-test-$(BACKEND)-$(GPU_ARCH)
build/frontend-multitu-fixture-test-$(BACKEND)-$(GPU_ARCH): tests/gpu_frontend_multitu_fixture_test.cu src/host_vfs.hpp src/gpu_preprocess.cuh src/gpu_lexer.cuh src/gpu_struct_index.cuh tests/gpu-runtime.mk
	mkdir -p build
	$(RUNTIME_CC) $(RUNTIME_FLAGS) -O0 -std=c++17 $< -o $@
