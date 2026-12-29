#include "../src/gpu_arch_d_extract.cuh"
#include <cstdio>
#include <vector>
int main() {
    constexpr uint32_t N = 65;
    std::vector<TuDesc> h_tus(N);
    for (uint32_t i = 0; i < N; ++i) h_tus[i].tok_count = i * 7u + 3u;
    TuDesc* d_tus = nullptr;
    uint32_t *d_keys = nullptr, *d_vals = nullptr;
    GPU_CHECK(gpu_runtime::allocate(&d_tus, sizeof(TuDesc) * N));
    GPU_CHECK(gpu_runtime::allocate(&d_keys, sizeof(uint32_t) * N));
    GPU_CHECK(gpu_runtime::allocate(&d_vals, sizeof(uint32_t) * N));
    GPU_CHECK(gpu_runtime::copy(d_tus, h_tus.data(), sizeof(TuDesc) * N, gpu_runtime::host_to_device));
    hipLaunchKernelGGL(k_extract_tu_toks, dim3(2), dim3(64), 0, 0, d_tus, N, d_keys, d_vals);
    GPU_CHECK(gpu_runtime::last_error());
    GPU_CHECK(gpu_runtime::synchronize());
    std::vector<uint32_t> keys(N), vals(N);
    GPU_CHECK(gpu_runtime::copy(keys.data(), d_keys, sizeof(uint32_t) * N, gpu_runtime::device_to_host));
    GPU_CHECK(gpu_runtime::copy(vals.data(), d_vals, sizeof(uint32_t) * N, gpu_runtime::device_to_host));
    GPU_CHECK(gpu_runtime::release(d_tus));
    GPU_CHECK(gpu_runtime::release(d_keys));
    GPU_CHECK(gpu_runtime::release(d_vals));
    for (uint32_t i = 0; i < N; ++i) {
        if (keys[i] != h_tus[i].tok_count || vals[i] != i) {
            std::fprintf(stderr, "FAIL TU=%u key=%u val=%u\n", i, keys[i], vals[i]);
            return 1;
        }
    }
    std::puts("PASS: production Architecture D token-count extraction kernel (65 TUs)");
    return 0;
}
