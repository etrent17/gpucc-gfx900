#pragma once
// Architecture D CUB call-site adapter for HIP. CUDA keeps native CUB.
#ifdef GPUCC_USE_HIP
#include <rocprim/rocprim.hpp>
#include "gpu_runtime.cuh"
namespace cub {
struct DeviceRadixSort {
    template<class K, class V>
    static gpu_runtime::Error SortPairsDescending(
        void* tmp, size_t& bytes, const K* ki, K* ko,
        const V* vi, V* vo, int count) {
        return rocprim::radix_sort_pairs_desc(tmp, bytes, ki, ko, vi, vo,
                                              static_cast<size_t>(count));
    }
};
struct DeviceReduce {
    template<class T>
    static gpu_runtime::Error Sum(void* tmp, size_t& bytes, const T* input, T* output, int count) {
        return rocprim::reduce(tmp, bytes, input, output, T(0), static_cast<size_t>(count), rocprim::plus<T>());
    }
};
struct DeviceScan {
    template<class T>
    static gpu_runtime::Error ExclusiveSum(
        void* tmp, size_t& bytes, const T* input, T* output, int count) {
        return rocprim::exclusive_scan(tmp, bytes, input, output,
                                       T(0), static_cast<size_t>(count),
                                       rocprim::plus<T>());
    }
};
}
#endif
