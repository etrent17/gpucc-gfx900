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
// Diagnostic-only mask widening. HIP gfx900 requires 64-bit mask types.
// Full-wave participation is NOT equivalent to CUDA 32-lane subgroup semantics.
// Do not execute Architecture D kernels until warp32 semantics are implemented
// and validated with targeted GPU fixtures.
#define GPUCC_ARCH_D_HIP_DIAGNOSTIC_MASK(mask) (static_cast<unsigned long long>(mask) | (static_cast<unsigned long long>(mask) << 32))
#define __ballot_sync(mask, pred) __ballot_sync(GPUCC_ARCH_D_HIP_DIAGNOSTIC_MASK(mask), pred)
#define __any_sync(mask, pred) __any_sync(GPUCC_ARCH_D_HIP_DIAGNOSTIC_MASK(mask), pred)
#define __all_sync(mask, pred) __all_sync(GPUCC_ARCH_D_HIP_DIAGNOSTIC_MASK(mask), pred)
#define __shfl_sync(mask, value, lane, ...) __shfl_sync(GPUCC_ARCH_D_HIP_DIAGNOSTIC_MASK(mask), value, lane, ##__VA_ARGS__)
#define __shfl_up_sync(mask, value, delta, ...) __shfl_up_sync(GPUCC_ARCH_D_HIP_DIAGNOSTIC_MASK(mask), value, delta, ##__VA_ARGS__)
#define __shfl_down_sync(mask, value, delta, ...) __shfl_down_sync(GPUCC_ARCH_D_HIP_DIAGNOSTIC_MASK(mask), value, delta, ##__VA_ARGS__)
#define __shfl_xor_sync(mask, value, lane_mask, ...) __shfl_xor_sync(GPUCC_ARCH_D_HIP_DIAGNOSTIC_MASK(mask), value, lane_mask, ##__VA_ARGS__)
#endif
