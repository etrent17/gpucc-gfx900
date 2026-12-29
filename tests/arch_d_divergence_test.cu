#include "../src/gpu_arch_d_primitives.cuh"
#include "../src/gpu_arch_d_hip_compat.cuh"
#include <cstdint>
#include <cstdio>

// Independent logical warp32 loop counts, matching Architecture D job-loop shape.
// Each half reaches its own shuffle collective; no production backend execution.
__global__ void k_divergence_probe(uint32_t* results) {
    const unsigned lane = threadIdx.x;
    const unsigned subgroup = lane >> 5;
    const unsigned local = lane & 31u;
    const unsigned iterations = subgroup ? 7u : 2u;
    uint32_t accum = 0u;
    for (unsigned i = 0; i < iterations; ++i) {
        uint32_t v = local == 0u ? (100u * subgroup + i + 1u) : 0u;
        uint32_t broadcast = __shfl_sync(0xFFFFFFFFu, v, 0);
        uint32_t voted = __any_sync(0xFFFFFFFFu, local == i);
        accum += broadcast + voted;
    }
    results[lane] = accum;
}
int main() {
    uint32_t* d = nullptr;
    uint32_t h[64] = {};
    GPU_CHECK(gpu_runtime::allocate(&d, sizeof(h)));
    hipLaunchKernelGGL(k_divergence_probe, dim3(1), dim3(64), 0, 0, d);
    GPU_CHECK(gpu_runtime::last_error());
    GPU_CHECK(gpu_runtime::synchronize());
    GPU_CHECK(gpu_runtime::copy(h, d, sizeof(h), gpu_runtime::device_to_host));
    GPU_CHECK(gpu_runtime::release(d));
    unsigned errors = 0;
    for (unsigned lane = 0; lane < 64; ++lane) {
        const uint32_t expected = lane < 32 ? 5u : 735u;
        if (h[lane] != expected) {
            if (errors < 10) std::printf("MISMATCH lane=%u got=%u expected=%u\n", lane, h[lane], expected);
            ++errors;
        }
    }
    if (errors) {
        std::printf("FAIL: %u independent subgroup-loop mismatches\n", errors);
        return 1;
    }
    std::puts("PASS: independent subgroup-loop collectives (2 vs 7 iterations)");
    return 0;
}
