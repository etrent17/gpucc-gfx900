#include "../src/gpu_arch_d_primitives.cuh"
#include "../src/gpu_arch_d_hip_compat.cuh"
#include "../src/gpu_x86_enc.cuh"
#include "../src/gpu_types.cuh"
#include "../src/gpu_ir.cuh"
#include "../src/gpu_elf.cuh"
#include <cstdio>
static_assert(sizeof(Elf64_Ehdr_Dev) == 64, "ELF64 header size");
static_assert(sizeof(Elf64_Shdr_Dev) == 64, "ELF64 section header size");
static_assert(sizeof(Elf64_Sym_Dev) == 24, "ELF64 symbol size");
static_assert(sizeof(Elf64_Rela_Dev) == 24, "ELF64 rela size");
int main() {
    std::puts("PASS: production gfx900 ELF64 declarations and ABI record sizes");
    return 0;
}
