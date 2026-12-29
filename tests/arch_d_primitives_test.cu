#include "../src/gpu_arch_d_primitives.cuh"
#include <cstdint>
#include <cstdio>
#include <vector>
int main() {
    constexpr int N = 257;
    std::vector<uint32_t> keys(N), vals(N);
    for (int i = 0; i < N; ++i) { keys[i] = static_cast<uint32_t>(N - i); vals[i] = static_cast<uint32_t>(i); }
    uint32_t *ki = nullptr, *ko = nullptr, *vi = nullptr, *vo = nullptr, *scan = nullptr, *sum = nullptr;
    void* temp = nullptr;
    GPU_CHECK(gpu_runtime::allocate(&ki, N * sizeof(uint32_t)));
    GPU_CHECK(gpu_runtime::allocate(&ko, N * sizeof(uint32_t)));
    GPU_CHECK(gpu_runtime::allocate(&vi, N * sizeof(uint32_t)));
    GPU_CHECK(gpu_runtime::allocate(&vo, N * sizeof(uint32_t)));
    GPU_CHECK(gpu_runtime::allocate(&scan, N * sizeof(uint32_t)));
    GPU_CHECK(gpu_runtime::allocate(&sum, sizeof(uint32_t)));
    GPU_CHECK(gpu_runtime::copy(ki, keys.data(), N * sizeof(uint32_t), gpu_runtime::host_to_device));
    GPU_CHECK(gpu_runtime::copy(vi, vals.data(), N * sizeof(uint32_t), gpu_runtime::host_to_device));
    size_t bytes = 0;
    GPU_CHECK(cub::DeviceRadixSort::SortPairsDescending(nullptr, bytes, ki, ko, vi, vo, N));
    GPU_CHECK(gpu_runtime::allocate(reinterpret_cast<unsigned char**>(&temp), bytes));
    GPU_CHECK(cub::DeviceRadixSort::SortPairsDescending(temp, bytes, ki, ko, vi, vo, N));
    GPU_CHECK(gpu_runtime::synchronize());
    std::vector<uint32_t> sorted(N), indices(N);
    GPU_CHECK(gpu_runtime::copy(sorted.data(), ko, N * sizeof(uint32_t), gpu_runtime::device_to_host));
    GPU_CHECK(gpu_runtime::copy(indices.data(), vo, N * sizeof(uint32_t), gpu_runtime::device_to_host));
    for (int i = 0; i < N; ++i) if (sorted[i] != static_cast<uint32_t>(N - i) || indices[i] != static_cast<uint32_t>(i)) {
        std::fprintf(stderr, "FAIL descending sort i=%d\n", i); return 1;
    }
    GPU_CHECK(gpu_runtime::release(temp)); temp = nullptr;
    bytes = 0;
    GPU_CHECK(cub::DeviceScan::ExclusiveSum(nullptr, bytes, ki, scan, N));
    GPU_CHECK(gpu_runtime::allocate(reinterpret_cast<unsigned char**>(&temp), bytes));
    GPU_CHECK(cub::DeviceScan::ExclusiveSum(temp, bytes, ki, scan, N));
    GPU_CHECK(gpu_runtime::synchronize());
    std::vector<uint32_t> prefix(N);
    GPU_CHECK(gpu_runtime::copy(prefix.data(), scan, N * sizeof(uint32_t), gpu_runtime::device_to_host));
    uint32_t running = 0;
    for (int i = 0; i < N; ++i) {
        if (prefix[i] != running) { std::fprintf(stderr, "FAIL scan i=%d got=%u expected=%u\n", i, prefix[i], running); return 1; }
        running += keys[i];
    }
    GPU_CHECK(gpu_runtime::release(temp)); temp = nullptr;
    bytes = 0;
    GPU_CHECK(cub::DeviceReduce::Sum(nullptr, bytes, ki, sum, N));
    GPU_CHECK(gpu_runtime::allocate(reinterpret_cast<unsigned char**>(&temp), bytes));
    GPU_CHECK(cub::DeviceReduce::Sum(temp, bytes, ki, sum, N));
    GPU_CHECK(gpu_runtime::synchronize());
    uint32_t total = 0;
    GPU_CHECK(gpu_runtime::copy(&total, sum, sizeof(total), gpu_runtime::device_to_host));
    if (total != running) { std::fprintf(stderr, "FAIL reduce got=%u expected=%u\n", total, running); return 1; }
    GPU_CHECK(gpu_runtime::release(temp));
    GPU_CHECK(gpu_runtime::release(ki)); GPU_CHECK(gpu_runtime::release(ko));
    GPU_CHECK(gpu_runtime::release(vi)); GPU_CHECK(gpu_runtime::release(vo));
    GPU_CHECK(gpu_runtime::release(scan)); GPU_CHECK(gpu_runtime::release(sum));
    std::puts("PASS: Architecture D rocPRIM descending sort, exclusive scan and reduce");
    return 0;
}
