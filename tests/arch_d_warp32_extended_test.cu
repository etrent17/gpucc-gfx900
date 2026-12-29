#include "../src/gpu_arch_d_primitives.cuh"
#include "../src/gpu_arch_d_hip_compat.cuh"
#include <cstdint>
#include <cstdio>

// Full participation only. Tests Architecture D's exact HIP wrappers.
__global__ void k_extended(uint32_t* out) {
    const unsigned lane = threadIdx.x;
    const unsigned sub = lane & 31u;
    const unsigned base = lane & 32u;
    const uint32_t v = lane + 100u;
    const uint32_t ballot = __ballot_sync(0xFFFFFFFFu, sub == (base ? 31u : 0u));
    const uint32_t any = __any_sync(0xFFFFFFFFu, sub == (base ? 31u : 0u));
    const uint32_t all = __all_sync(0xFFFFFFFFu, sub < 32u);
    const uint32_t not_all = __all_sync(0xFFFFFFFFu, sub < 31u);
    const uint32_t sh0 = __shfl_sync(0xFFFFFFFFu, v, 0);
    const uint32_t sh31 = __shfl_sync(0xFFFFFFFFu, v, 31);
    const uint32_t up = __shfl_up_sync(0xFFFFFFFFu, v, 1);
    const uint32_t down = __shfl_down_sync(0xFFFFFFFFu, v, 1);
    const uint32_t xor1 = __shfl_xor_sync(0xFFFFFFFFu, v, 1);
    uint32_t sum = sub + 1u;
    for (int offset = 16; offset > 0; offset >>= 1) {
        const uint32_t other = __shfl_down_sync(0xFFFFFFFFu, sum, offset);
        if (sub + static_cast<unsigned>(offset) < 32u) sum += other;
    }
    const uint32_t vals[10] = {ballot, any, all, not_all, sh0, sh31, up, down, xor1, sum};
    for (unsigned i = 0; i < 10; ++i) out[lane * 10u + i] = vals[i];
}
int main() {
    uint32_t* d = nullptr;
    uint32_t h[64 * 10] = {};
    GPU_CHECK(gpu_runtime::allocate(&d, sizeof(h)));
    hipLaunchKernelGGL(k_extended, dim3(1), dim3(64), 0, 0, d);
    GPU_CHECK(gpu_runtime::last_error());
    GPU_CHECK(gpu_runtime::synchronize());
    GPU_CHECK(gpu_runtime::copy(h, d, sizeof(h), gpu_runtime::device_to_host));
    GPU_CHECK(gpu_runtime::release(d));
    unsigned errors = 0;
    for (unsigned lane = 0; lane < 64; ++lane) {
        const unsigned sub = lane & 31u, base = lane & 32u;
        uint32_t sum = 0;
        for (unsigned k = sub; k < 32; ++k) sum += k + 1;
        const uint32_t expected[10] = {
            base ? 0x80000000u : 1u, 1u, 1u, 0u,
            base + 100u, base + 131u,
            (sub ? lane - 1u : lane) + 100u,
            (sub < 31u ? lane + 1u : lane) + 100u,
            (lane ^ 1u) + 100u, sum
        };
        for (unsigned i = 0; i < 10; ++i) {
            if (h[lane * 10u + i] != expected[i]) {
                if (errors < 12)
                    std::printf("MISMATCH lane=%u field=%u got=%u expected=%u\n",
                                lane, i, h[lane * 10u + i], expected[i]);
                ++errors;
            }
        }
    }
    if (errors) {
        std::printf("FAIL: %u extended warp32 mismatches\n", errors);
        return 1;
    }
    std::puts("PASS: extended Architecture D warp32 full-participation operations");
    return 0;
}
