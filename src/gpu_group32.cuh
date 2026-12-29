#pragma once
#include "gpu_runtime.cuh"
#include <stdint.h>

// Contract: all 32 lanes of each logical group participate.
// Barrier requires every thread in the block to participate.
namespace gpu_group32 {
__device__ inline unsigned lane() { return threadIdx.x & 31u; }
__device__ inline uint32_t ballot(bool pred) {
#ifdef GPUCC_USE_HIP
    unsigned long long bits=__ballot(pred);
    return uint32_t(bits >> ((threadIdx.x % warpSize) & ~31u));
#else
    return __ballot_sync(0xffffffffu,pred);
#endif
}
__device__ inline bool all(bool pred) { return ballot(pred)==0xffffffffu; }
template<class T> __device__ inline T shuffle(T value,int src) {
#ifdef GPUCC_USE_HIP
    return __shfl(value,src,32);
#else
    return __shfl_sync(0xffffffffu,value,src,32);
#endif
}
template<class T> __device__ inline uint32_t match_any(T value) {
    uint32_t mask=0;
    #pragma unroll
    for(int src=0;src<32;++src) {
        T other=shuffle(value,src);
        if(value==other) mask |= (uint32_t(1) << src);
    }
    return mask;
}
__device__ inline void block_barrier() { __syncthreads(); }
}
