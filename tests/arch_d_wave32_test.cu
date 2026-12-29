#include "../src/gpu_runtime.cuh"
#include <cstdint>
#include <cstdio>
#include <cstdlib>

// Independent gfx900 wave64 / logical warp32 probe.
// Does not include Architecture D's diagnostic mask macros.
__global__ void k_wave32_probe(uint32_t* out) {
    const unsigned lane = threadIdx.x & 63u;
    const unsigned sub = lane & 31u;
    const unsigned long long full = ~0ull;
    const uint32_t value = lane;
    const uint32_t broadcast = __shfl_sync(full, value, 0, 32);
    const uint32_t up = __shfl_up_sync(full, value, 1, 32);
    const uint32_t down = __shfl_down_sync(full, value, 1, 32);
    const uint32_t xored = __shfl_xor_sync(full, value, 1, 32);
    const unsigned long long ballot = __ballot_sync(full, sub == 0u);
    out[lane * 5u + 0u] = broadcast;
    out[lane * 5u + 1u] = up;
    out[lane * 5u + 2u] = down;
    out[lane * 5u + 3u] = xored;
    out[lane * 5u + 4u] = static_cast<uint32_t>(ballot >> (lane & 32u));
}
int main() {
    uint32_t* dev = nullptr;
    uint32_t host[64 * 5] = {};
    GPU_CHECK(gpu_runtime::allocate(&dev, sizeof(host)));
    hipLaunchKernelGGL(k_wave32_probe, dim3(1), dim3(64), 0, 0, dev);
    GPU_CHECK(gpu_runtime::last_error());
    GPU_CHECK(gpu_runtime::synchronize());
    GPU_CHECK(gpu_runtime::copy(host, dev, sizeof(host), gpu_runtime::device_to_host));
    GPU_CHECK(gpu_runtime::release(dev));
    for (unsigned lane = 0; lane < 64; ++lane) {
        const unsigned sub = lane & 31u, base = lane & 32u;
        const uint32_t expect[5] = {
            base, sub ? lane - 1u : lane,
            sub == 31u ? lane : lane + 1u,
            lane ^ 1u, 1u
        };
        for (unsigned j = 0; j < 5; ++j) {
            if (host[lane * 5u + j] != expect[j]) {
                std::fprintf(stderr, "FAIL lane=%u field=%u got=%u expected=%u\n",
                             lane, j, host[lane * 5u + j], expect[j]);
                return 1;
            }
        }
    }
    std::puts("PASS: gfx900 wave64 logical warp32 shuffles and split ballot");
    return 0;
}
