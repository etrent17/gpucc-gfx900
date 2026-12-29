#include "../src/gpu_arch_d_primitives.cuh"
#include "../src/gpu_arch_d_hip_compat.cuh"
#include "../src/gpu_x86_enc.cuh"
#include "../src/gpu_types.cuh"
#include "../src/gpu_ir.cuh"
#include <cstdio>
#include <cstdint>

// Compile-only production IR lowering integration gate.
// Linking/executing the kernel is a separate milestone.
static_assert(sizeof(IrFuncMeta) > 0, "IR metadata must be complete");
static_assert(IR_RET != IR_MOV_RI32, "IR opcode definitions must be distinct");
int main() {
    std::puts("PASS: Architecture D IR lowering headers compiled for gfx900");
    return 0;
}
