#include "../src/gpu_arch_d_primitives.cuh"
#include "../src/gpu_arch_d_hip_compat.cuh"
#include <cstdint>
#include <cstdio>

// All 64 lanes execute every collective. Predicates differ between halves.
__global__ void k_nonuniform(uint32_t* out) {
    const unsigned lane = threadIdx.x;
    const unsigned sub = lane & 31u;
    const unsigned half = lane >> 5;
    const int p = half ? (sub < 16u) : ((sub & 1u) == 0u);
    const uint32_t ballot = __ballot_sync(0xFFFFFFFFu, p);
    const uint32_t any = __any_sync(0xFFFFFFFFu, p);
    const uint32_t all = __all_sync(0xFFFFFFFFu, p);
    const uint32_t all_true = __all_sync(0xFFFFFFFFu, sub < 32u);
    const uint32_t none = __any_sync(0xFFFFFFFFu, sub >= 32u);
    out[lane * 5u] = ballot;
    out[lane * 5u + 1u] = any;
    out[lane * 5u + 2u] = all;
    out[lane * 5u + 3u] = all_true;
    out[lane * 5u + 4u] = none;
}
int main() {
    uint32_t* dev = nullptr;
    uint32_t host[64 * 5] = {};
    GPU_CHECK(gpu_runtime::allocate(&dev, sizeof(host)));
    hipLaunchKernelGGL(k_nonuniform, dim3(1), dim3(64), 0, 0, dev);
    GPU_CHECK(gpu_runtime::last_error());
    GPU_CHECK(gpu_runtime::synchronize());
    GPU_CHECK(gpu_runtime::copy(host, dev, sizeof(host), gpu_runtime::device_to_host));
    GPU_CHECK(gpu_runtime::release(dev));
    unsigned mismatches = 0;
    for (unsigned lane = 0; lane < 64; ++lane) {
        const uint32_t expected[5] = {
            lane < 32u ? 0x55555555u : 0x0000FFFFu,
            1u, 0u, 1u, 0u
        };
        for (unsigned i = 0; i < 5; ++i) {
            if (host[lane * 5u + i] != expected[i]) {
                if (mismatches < 10)
                    std::printf("MISMATCH lane=%u field=%u got=%u expected=%u\n",
                                lane, i, host[lane * 5u + i], expected[i]);
                ++mismatches;
            }
        }
    }
    if (mismatches) {
        std::printf("FAIL: %u nonuniform-predicate mismatches\n", mismatches);
        return 1;
    }
    std::puts("PASS: Architecture D subgroup votes with nonuniform predicates");
    return 0;
}
