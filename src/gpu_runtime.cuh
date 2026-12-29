#pragma once
#include <cstdio>
#include <cstdlib>

#if defined(GPUCC_USE_HIP)
#include <hip/hip_runtime.h>
namespace gpu_runtime {
using Error = hipError_t;
using DeviceProperties = hipDeviceProp_t;
inline constexpr Error success = hipSuccess;
inline constexpr auto host_to_device = hipMemcpyHostToDevice;
inline constexpr auto device_to_host = hipMemcpyDeviceToHost;
template<class T> inline Error allocate(T** p, size_t n) { return hipMalloc(p, n); }
inline Error release(void* p) { return hipFree(p); }
inline Error copy(void* d, const void* s, size_t n, hipMemcpyKind k) { return hipMemcpy(d,s,n,k); }
inline Error clear(void* p, int v, size_t n) { return hipMemset(p,v,n); }
inline Error synchronize() { return hipDeviceSynchronize(); }
inline Error last_error() { return hipGetLastError(); }
inline Error device_count(int* n) { return hipGetDeviceCount(n); }
inline Error set_device(int n) { return hipSetDevice(n); }
inline Error properties(DeviceProperties* p,int n) { return hipGetDeviceProperties(p,n); }
inline const char* error_string(Error e) { return hipGetErrorString(e); }
}
#else
#include <cuda_runtime.h>
namespace gpu_runtime {
using Error = cudaError_t;
using DeviceProperties = cudaDeviceProp;
inline constexpr Error success = cudaSuccess;
inline constexpr auto host_to_device = cudaMemcpyHostToDevice;
inline constexpr auto device_to_host = cudaMemcpyDeviceToHost;
template<class T> inline Error allocate(T** p, size_t n) { return cudaMalloc(p, n); }
inline Error release(void* p) { return cudaFree(p); }
inline Error copy(void* d, const void* s, size_t n, cudaMemcpyKind k) { return cudaMemcpy(d,s,n,k); }
inline Error clear(void* p, int v, size_t n) { return cudaMemset(p,v,n); }
inline Error synchronize() { return cudaDeviceSynchronize(); }
inline Error last_error() { return cudaGetLastError(); }
inline Error device_count(int* n) { return cudaGetDeviceCount(n); }
inline Error set_device(int n) { return cudaSetDevice(n); }
inline Error properties(DeviceProperties* p,int n) { return cudaGetDeviceProperties(p,n); }
inline const char* error_string(Error e) { return cudaGetErrorString(e); }
}
#endif

#define GPU_CHECK(call) do { \
    const auto gpucc_error = (call); \
    if (gpucc_error != gpu_runtime::success) { \
        std::fprintf(stderr, "[GPU ERROR] %s:%d: %s\n", __FILE__, __LINE__, gpu_runtime::error_string(gpucc_error)); \
        std::exit(EXIT_FAILURE); \
    } \
} while (0)
