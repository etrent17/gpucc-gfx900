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
using Event = hipEvent_t;
inline constexpr auto device_to_device = hipMemcpyDeviceToDevice;
inline Error current_device(int* n) { return hipGetDevice(n); }
template<class T> inline Error allocate_host(T** p, size_t n) { return hipHostMalloc(reinterpret_cast<void**>(p),n); }
inline Error release_host(void* p) { return hipHostFree(p); }
inline Error event_create(Event* e) { return hipEventCreate(e); }
inline Error event_record(Event e) { return hipEventRecord(e,0); }
inline Error event_synchronize(Event e) { return hipEventSynchronize(e); }
inline Error event_elapsed(float* ms, Event a, Event b) { return hipEventElapsedTime(ms,a,b); }
inline Error event_destroy(Event e) { return hipEventDestroy(e); }
template<class K> inline Error prefer_shared(K kernel, int percent) { (void)kernel; (void)percent; return success; }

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
using Event = cudaEvent_t;
inline constexpr auto device_to_device = cudaMemcpyDeviceToDevice;
inline Error current_device(int* n) { return cudaGetDevice(n); }
template<class T> inline Error allocate_host(T** p, size_t n) { return cudaMallocHost(reinterpret_cast<void**>(p),n); }
inline Error release_host(void* p) { return cudaFreeHost(p); }
inline Error event_create(Event* e) { return cudaEventCreate(e); }
inline Error event_record(Event e) { return cudaEventRecord(e,0); }
inline Error event_synchronize(Event e) { return cudaEventSynchronize(e); }
inline Error event_elapsed(float* ms, Event a, Event b) { return cudaEventElapsedTime(ms,a,b); }
inline Error event_destroy(Event e) { return cudaEventDestroy(e); }
template<class K> inline Error prefer_shared(K kernel, int percent) { return cudaFuncSetAttribute((const void*)kernel,cudaFuncAttributePreferredSharedMemoryCarveout,percent); }

}
#endif

#define GPU_CHECK(call) do { \
    const auto gpucc_error = (call); \
    if (gpucc_error != gpu_runtime::success) { \
        std::fprintf(stderr, "[GPU ERROR] %s:%d: %s\n", __FILE__, __LINE__, gpu_runtime::error_string(gpucc_error)); \
        std::exit(EXIT_FAILURE); \
    } \
} while (0)
