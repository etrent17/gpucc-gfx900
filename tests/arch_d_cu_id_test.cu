#include "../src/gpu_runtime.cuh"
#include <cstdint>
#include <cstdio>
#include <vector>
#include <set>

// Diagnostic of Architecture D's gfx900 hardware-ID mapping.
// Repeated launches improve coverage; absence of collisions does not prove
// scheduler safety or validate concurrent heavy-function scheduling.
__global__ void k_cu_id_probe(uint32_t* ids, uint32_t n) {
    uint32_t hwid = 0u;
    asm volatile("s_getreg_b32 %0, hwreg(HW_REG_HW_ID)" : "=s"(hwid));
    uint32_t cu = ((hwid >> 8) & 0xFu) |
                  (((hwid >> 12) & 1u) << 4) |
                  (((hwid >> 13) & 3u) << 5);
    uint32_t i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) ids[i] = (hwid << 8) | cu;
}
int main() {
    constexpr uint32_t N = 8192;
    uint32_t* dev = nullptr;
    std::vector<uint32_t> host(N);
    GPU_CHECK(gpu_runtime::allocate(&dev, N * sizeof(uint32_t)));
    std::set<unsigned> unique_cu;
    for (int pass = 0; pass < 8; ++pass) {
        hipLaunchKernelGGL(k_cu_id_probe, dim3(N / 64), dim3(64), 0, 0, dev, N);
        GPU_CHECK(gpu_runtime::last_error());
        GPU_CHECK(gpu_runtime::synchronize());
        GPU_CHECK(gpu_runtime::copy(host.data(), dev, N * sizeof(uint32_t), gpu_runtime::device_to_host));
        for (uint32_t packed : host) {
            uint32_t cu = packed & 0xFFu;
            if (cu >= 128u) {
                std::fprintf(stderr, "FAIL: CU index %u out of range\n", cu);
                return 1;
            }
            unique_cu.insert(cu);
        }
    }
    GPU_CHECK(gpu_runtime::release(dev));
    std::printf("PASS: CU identifiers in [0,127]; observed %zu unique IDs over 8 launches\n", unique_cu.size());
    std::puts("NOTE: verify observed count against expected physical CUs; scheduling correctness is not established.");
    return 0;
}
