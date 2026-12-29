#include "../src/gpu_arch_d_primitives.cuh"
#include "../src/gpu_arch_d_hip_compat.cuh"
#include <cstdint>
#include <cstdio>

// Each branch names exactly its participating logical lanes.
// Unsuffixed HIP shuffles ignore the mask: every source below participates.
__device__ __forceinline__ void check_branch(uint32_t* out, unsigned mask,
                                             unsigned lane, unsigned src,
                                             unsigned seed, unsigned tag) {
    unsigned sub = lane & 31u;
    uint32_t v = lane + 100u + seed;
    out[0] = __ballot_sync(mask, ((sub + seed) & 3u) == 0u);
    out[1] = __any_sync(mask, ((sub + seed) & 3u) == 0u);
    out[2] = __all_sync(mask, 1);
    out[3] = __all_sync(mask, sub != src);
    out[4] = __shfl_sync(mask, v, src);
    out[5] = tag;
}
__global__ void k_divergence(uint32_t* out, unsigned seed) {
    unsigned lane = threadIdx.x, sub = lane & 31u, base = lane & 32u;
    unsigned mask = ((base != 0u) ^ ((seed & 1u) != 0u))
                    ? 0x0000ffffu : 0x55555555u;
    uint32_t* row = out + lane * 9u;
    if (mask & (1u << sub)) {
        check_branch(row, mask, lane, 0u, seed, 1u);
    } else {
        check_branch(row, ~mask, lane, mask == 0x0000ffffu ? 16u : 1u, seed, 2u);
    }
    // Both logical subwarps reconverge before full-mask operations.
    row[6] = __ballot_sync(0xffffffffu, sub == (base ? 31u : 0u));
    row[7] = __shfl_sync(0xffffffffu, lane + 100u + seed, 31);
    row[8] = __all_sync(0xffffffffu, 1);
}
int main() {
    uint32_t* d = nullptr;
    uint32_t h[64 * 9] = {};
    GPU_CHECK(gpu_runtime::allocate(&d, sizeof(h)));
    unsigned errors = 0;
    for (unsigned seed = 0; seed < 64; ++seed) {
        hipLaunchKernelGGL(k_divergence, dim3(1), dim3(64), 0, 0, d, seed);
        GPU_CHECK(gpu_runtime::last_error());
        GPU_CHECK(gpu_runtime::synchronize());
        GPU_CHECK(gpu_runtime::copy(h, d, sizeof(h), gpu_runtime::device_to_host));
        for (unsigned lane = 0; lane < 64; ++lane) {
            unsigned sub = lane & 31u, base = lane & 32u;
            unsigned mask = ((base != 0u) ^ ((seed & 1u) != 0u))
                            ? 0x0000ffffu : 0x55555555u;
            bool first = (mask & (1u << sub)) != 0;
            unsigned src = first ? 0u : (mask == 0x0000ffffu ? 16u : 1u);
            unsigned active = first ? mask : ~mask;
            uint32_t ballot = 0;
            for (unsigned k = 0; k < 32; ++k)
                if ((active & (1u << k)) && ((k + seed) & 3u) == 0u)
                    ballot |= 1u << k;
            const uint32_t expected[9] = {
                ballot, ballot != 0u, 1u, 0u, base + src + 100u + seed,
                first ? 1u : 2u, base ? 0x80000000u : 1u,
                base + 131u + seed, 1u
            };
            for (unsigned i = 0; i < 9; ++i) {
                if (h[lane * 9u + i] != expected[i]) {
                    if (errors < 12)
                        std::printf("MISMATCH seed=%u lane=%u field=%u got=%u expected=%u\n",
                                    seed, lane, i, h[lane * 9u + i], expected[i]);
                    ++errors;
                }
            }
        }
    }
    GPU_CHECK(gpu_runtime::release(d));
    if (errors) {
        std::printf("FAIL: %u divergent warp32 mismatches\n", errors);
        return 1;
    }
    std::puts("PASS: Architecture D warp32 divergence/reconvergence (64 launches)");
    return 0;
}
