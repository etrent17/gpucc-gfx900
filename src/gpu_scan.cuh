#pragma once
#include "gpu_runtime.cuh"
#if defined(GPUCC_USE_HIP)
#include <rocprim/rocprim.hpp>
#else
#include <cub/cub.cuh>
#endif
namespace gpu_scan {
template<class In,class Out,class Op,class T>
inline gpu_runtime::Error exclusive_scan(void* scratch,size_t& bytes,In in,Out out,Op op,T init,size_t n) {
#ifdef GPUCC_USE_HIP
    return rocprim::exclusive_scan(scratch,bytes,in,out,init,n,op);
#else
    return cub::DeviceScan::ExclusiveScan(scratch,bytes,in,out,op,init,n);
#endif
}
template<class T> struct Sum {
    __host__ __device__ T operator()(T a,T b) const { return a+b; }
};
template<class T>
inline gpu_runtime::Error exclusive_sum(void* scratch,size_t& bytes,const T* in,T* out,size_t n) {
    return exclusive_scan(scratch,bytes,in,out,Sum<T>{},T{},n);
}
}
