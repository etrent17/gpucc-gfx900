#include "../src/gpu_arch_d_primitives.cuh"
#include "../src/gpu_arch_d_hip_compat.cuh"
#include <cstdint>
#include <cstdio>

// Exercise the exact Architecture D diagnostic mask macros, not native HIP calls.
// This test is expected to expose cross-half ballot semantics if present.
__global__ void k_arch_d_mask_probe(uint32_t* out) {
    const unsigned lane = threadIdx.x;
    const unsigned subgroup = lane & 31u;
    const uint32_t mask = __ballot_sync(0xFFFFFFFFu, subgroup == 0u);
    const uint32_t any = __any_sync(0xFFFFFFFFu, subgroup == 0u);
    const uint32_t sh = __shfl_sync(0xFFFFFFFFu, lane, 0);
    out[lane * 3u] = mask;
    out[lane * 3u + 1u] = any;
    out[lane * 3u + 2u] = sh;
}
int main() {
    uint32_t* d = nullptr;
    uint32_t h[64 * 3] = {};
    GPU_CHECK(gpu_runtime::allocate(&d, sizeof(h)));
    hipLaunchKernelGGL(k_arch_d_mask_probe, dim3(1), dim3(64), 0, 0, d);
    GPU_CHECK(gpu_runtime::last_error());
    GPU_CHECK(gpu_runtime::synchronize());
    GPU_CHECK(gpu_runtime::copy(h, d, sizeof(h), gpu_runtime::device_to_host));
    GPU_CHECK(gpu_runtime::release(d));
    unsigned mismatches = 0;
    for (unsigned lane = 0; lane < 64; ++lane) {
        const uint32_t expected[3] = {1u, 1u, lane & 32u};
        for (unsigned j = 0; j < 3; ++j) {
            if (h[lane * 3u + j] != expected[j]) {
                if (mismatches < 8)
                    std::printf("MISMATCH lane=%u field=%u got=%u expected=%u\n",
                                lane, j, h[lane * 3u + j], expected[j]);
                ++mismatches;
            }
        }
    }
    if (mismatches) {
        std::printf("FAIL: Architecture D diagnostic macros differ from CUDA warp32 semantics (%u mismatches)\n", mismatches);
        return 1;
    }
    std::puts("PASS: tested Architecture D diagnostic macro warp32 semantics");
    return 0;
}
