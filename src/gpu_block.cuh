#pragma once
#include "gpu_runtime.cuh"
#ifdef GPUCC_USE_HIP
#include <rocprim/block/block_reduce.hpp>
#include <rocprim/block/block_scan.hpp>
#else
#include <cub/cub.cuh>
#endif
namespace gpu_block {
template<class T,unsigned Threads> struct Reduce {
#ifdef GPUCC_USE_HIP
 using Impl=rocprim::block_reduce<T,Threads>;
 using TempStorage=typename Impl::storage_type;
 __device__ explicit Reduce(TempStorage& s):s_(s){}
 __device__ T sum(T x){T y{};Impl().reduce(x,y,s_);return y;}
#else
 using Impl=cub::BlockReduce<T,Threads>;
 using TempStorage=typename Impl::TempStorage;
 __device__ explicit Reduce(TempStorage& s):s_(s){}
 __device__ T sum(T x){return Impl(s_).Sum(x);}
#endif
private: TempStorage& s_;
};
template<class T,unsigned Threads> struct Scan {
#ifdef GPUCC_USE_HIP
 using Impl=rocprim::block_scan<T,Threads>;
 using TempStorage=typename Impl::storage_type;
 __device__ explicit Scan(TempStorage& s):s_(s){}
 __device__ void exclusive_sum(T x,T& y){Impl().exclusive_scan(x,y,T{},s_);}
#else
 using Impl=cub::BlockScan<T,Threads>;
 using TempStorage=typename Impl::TempStorage;
 __device__ explicit Scan(TempStorage& s):s_(s){}
 __device__ void exclusive_sum(T x,T& y){Impl(s_).ExclusiveSum(x,y);}
#endif
private: TempStorage& s_;
};
}
