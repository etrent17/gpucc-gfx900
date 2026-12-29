#pragma once
// Stage 4 diagnostic bridge for Architecture D host CUDA runtime calls.
// Scoped to arch_d.cu under GPUCC_USE_HIP; not included in CUDA builds.
#ifdef GPUCC_USE_HIP
#include <hip/hip_runtime.h>
using cudaEvent_t = hipEvent_t;
using cudaStream_t = hipStream_t;
#define cudaMalloc hipMalloc
#define cudaFree hipFree
#define cudaMallocHost hipHostMalloc
#define cudaMemcpy hipMemcpy
#define cudaMemcpyAsync hipMemcpyAsync
#define cudaMemcpyHostToDevice hipMemcpyHostToDevice
#define cudaMemcpyDeviceToHost hipMemcpyDeviceToHost
#define cudaMemcpyDeviceToDevice hipMemcpyDeviceToDevice
#define cudaMemset hipMemset
#define cudaMemsetAsync hipMemsetAsync
#define cudaEventCreate hipEventCreate
#define cudaEventCreateWithFlags hipEventCreateWithFlags
#define cudaEventDestroy hipEventDestroy
#define cudaEventRecord hipEventRecord
#define cudaEventSynchronize hipEventSynchronize
#define cudaEventElapsedTime hipEventElapsedTime
#define cudaEventDisableTiming hipEventDisableTiming
#define cudaStreamCreateWithFlags hipStreamCreateWithFlags
#define cudaStreamNonBlocking hipStreamNonBlocking
#define cudaStreamWaitEvent hipStreamWaitEvent
#define cudaStreamSynchronize hipStreamSynchronize
#define cudaFuncSetAttribute hipFuncSetAttribute
#define cudaFuncAttributePreferredSharedMemoryCarveout hipFuncAttributePreferredSharedMemoryCarveout
#define cudaOccupancyMaxActiveBlocksPerMultiprocessor hipOccupancyMaxActiveBlocksPerMultiprocessor
// CUDA __nanosleep is a device-side backoff hint, not a synchronization primitive.
// AMD GCN sleep uses an immediate wait-state count; preserve polling loops.
__device__ __forceinline__ void gpucc_arch_d_nanosleep(unsigned int cycles) {
    (void)cycles;
    __builtin_amdgcn_s_sleep(1);
}
#define __nanosleep gpucc_arch_d_nanosleep
// CUDA warp32 semantics over gfx900 wave64. Current Architecture D
// call sites use full 0xFFFFFFFFu masks; partial/divergent masks need
// separate validation before production execution.
__device__ __forceinline__ unsigned gpucc_arch_d_lane64() {
    unsigned lo = __builtin_amdgcn_mbcnt_lo(~0u, 0u);
    return __builtin_amdgcn_mbcnt_hi(~0u, lo);
}
__device__ __forceinline__ unsigned long long gpucc_arch_d_full_mask(unsigned) {
    return ~0ull;
}
__device__ __forceinline__ uint32_t gpucc_arch_d_ballot(unsigned mask, int pred) {
    #ifdef GPUCC_ARCH_D_EXPERIMENTAL_DIVERGENCE
    const unsigned long long bits = __ballot(pred);
#else
    const unsigned long long bits = __ballot_sync(gpucc_arch_d_full_mask(mask), pred);
#endif
    return static_cast<uint32_t>(bits >> (gpucc_arch_d_lane64() & 32u)) & mask;
}
__device__ __forceinline__ int gpucc_arch_d_any(unsigned mask, int pred) {
    return gpucc_arch_d_ballot(mask, pred) != 0u;
}
__device__ __forceinline__ int gpucc_arch_d_all(unsigned mask, int pred) {
    return gpucc_arch_d_ballot(mask, pred) == mask;
}
template<class T>
__device__ __forceinline__ T gpucc_arch_d_shfl(unsigned mask, T value, int src, int width = 32) {
    #ifdef GPUCC_ARCH_D_EXPERIMENTAL_DIVERGENCE
    return __shfl(value, src, width);
#else
    return __shfl_sync(gpucc_arch_d_full_mask(mask), value, src, width);
#endif
}
template<class T>
__device__ __forceinline__ T gpucc_arch_d_shfl_up(unsigned mask, T value, unsigned delta, int width = 32) {
    #ifdef GPUCC_ARCH_D_EXPERIMENTAL_DIVERGENCE
    return __shfl_up(value, delta, width);
#else
    return __shfl_up_sync(gpucc_arch_d_full_mask(mask), value, delta, width);
#endif
}
template<class T>
__device__ __forceinline__ T gpucc_arch_d_shfl_down(unsigned mask, T value, unsigned delta, int width = 32) {
    #ifdef GPUCC_ARCH_D_EXPERIMENTAL_DIVERGENCE
    return __shfl_down(value, delta, width);
#else
    return __shfl_down_sync(gpucc_arch_d_full_mask(mask), value, delta, width);
#endif
}
template<class T>
__device__ __forceinline__ T gpucc_arch_d_shfl_xor(unsigned mask, T value, int lane_mask, int width = 32) {
    #ifdef GPUCC_ARCH_D_EXPERIMENTAL_DIVERGENCE
    return __shfl_xor(value, lane_mask, width);
#else
    return __shfl_xor_sync(gpucc_arch_d_full_mask(mask), value, lane_mask, width);
#endif
}
// Define adapters only after HIP/rocPRIM declarations have been included.
#define __ballot_sync(mask, pred) gpucc_arch_d_ballot(mask, pred)
#define __any_sync(mask, pred) gpucc_arch_d_any(mask, pred)
#define __all_sync(mask, pred) gpucc_arch_d_all(mask, pred)
#define __shfl_sync(mask, value, lane, ...) gpucc_arch_d_shfl(mask, value, lane, ##__VA_ARGS__)
#define __shfl_up_sync(mask, value, delta, ...) gpucc_arch_d_shfl_up(mask, value, delta, ##__VA_ARGS__)
#define __shfl_down_sync(mask, value, delta, ...) gpucc_arch_d_shfl_down(mask, value, delta, ##__VA_ARGS__)
#define __shfl_xor_sync(mask, value, lane_mask, ...) gpucc_arch_d_shfl_xor(mask, value, lane_mask, ##__VA_ARGS__)
#endif
