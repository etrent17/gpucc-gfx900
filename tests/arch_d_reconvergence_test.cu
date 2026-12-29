#include "../src/gpu_arch_d_primitives.cuh"
#include "../src/gpu_arch_d_hip_compat.cuh"
#include <cstdint>
#include <cstdio>

// Lane-divergent work followed by reconverged collectives. Does NOT
// assert support for a collective reached by only part of a subgroup.
__global__ void k_reconverged(uint32_t* out) {
    const unsigned lane = threadIdx.x;
    const unsigned sub = lane & 31u;
    const unsigned half = lane >> 5;
    uint32_t value = 0;
    if ((sub & 1u) == 0u) {
        value = half ? 100u + sub : sub;
    } else {
        value = half ? 200u + sub : 50u + sub;
    }
    // Both paths have reconverged before the collective.
    const uint32_t mask = __ballot_sync(0xFFFFFFFFu, value >= 100u);
    const uint32_t first = __shfl_sync(0xFFFFFFFFu, value, 0);
    const uint32_t last = __shfl_sync(0xFFFFFFFFu, value, 31);
    out[lane * 3u] = mask;
    out[lane * 3u + 1u] = first;
    out[lane * 3u + 2u] = last;
}
int main() {
    uint32_t* dev = nullptr;
    uint32_t host[64 * 3] = {};
    GPU_CHECK(gpu_runtime::allocate(&dev, sizeof(host)));
    hipLaunchKernelGGL(k_reconverged, dim3(1), dim3(64), 0, 0, dev);
    GPU_CHECK(gpu_runtime::last_error());
    GPU_CHECK(gpu_runtime::synchronize());
    GPU_CHECK(gpu_runtime::copy(host, dev, sizeof(host), gpu_runtime::device_to_host));
    GPU_CHECK(gpu_runtime::release(dev));
    unsigned errors = 0;
    for (unsigned lane = 0; lane < 64; ++lane) {
        const unsigned half = lane >> 5;
        const uint32_t expected[3] = {
            half ? 0xFFFFFFFFu : 0u,
            half ? 100u : 0u,
            half ? 231u : 81u
        };
        for (unsigned i = 0; i < 3; ++i) {
            if (host[lane * 3u + i] != expected[i]) {
                if (errors < 10) std::printf("MISMATCH lane=%u field=%u got=%u expected=%u\n",
                    lane, i, host[lane * 3u + i], expected[i]);
                ++errors;
            }
        }
    }
    if (errors) {
        std::printf("FAIL: %u reconverged-lane mismatches\n", errors);
        return 1;
    }
    std::puts("PASS: lane-divergent work followed by reconverged warp32 collectives");
    return 0;
}
