CC ?= cc
GPU_ARCH ?= gfx900
.PHONY: arch-d-integrated-link-test
arch-d-integrated-link-test:
	test -f build/arch-d-integrated-$(GPU_ARCH).o
	$(CC) -o build/arch-d-integrated-cpu-test tests/arch_d_integrated_harness.c build/arch-d-integrated-$(GPU_ARCH).o
	./build/arch-d-integrated-cpu-test
