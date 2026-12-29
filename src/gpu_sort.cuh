#pragma once
#include "gpu_runtime.cuh"
#include <cstdint>
#include <cstddef>
#ifdef GPUCC_USE_HIP
#include <rocprim/rocprim.hpp>
#else
#include <cub/cub.cuh>
#endif

// Non-overlapping input/output buffers. Query scratch size with scratch=nullptr.
// Sorts ascending, stably. Bit ranges are [begin_bit,end_bit).
namespace gpu_sort {
template<class Key>
inline gpu_runtime::Error sort_keys(void* scratch, size_t& bytes,
                                   const Key* input, Key* output, size_t count,
                                   unsigned begin_bit=0, unsigned end_bit=sizeof(Key)*8) {
#ifdef GPUCC_USE_HIP
    return rocprim::radix_sort_keys(scratch,bytes,input,output,count,begin_bit,end_bit);
#else
    return cub::DeviceRadixSort::SortKeys(scratch,bytes,input,output,count,begin_bit,end_bit);
#endif
}
template<class Key,class Value>
inline gpu_runtime::Error sort_pairs(void* scratch, size_t& bytes,
                                    const Key* keys_in, Key* keys_out,
                                    const Value* vals_in, Value* vals_out,
                                    size_t count, unsigned begin_bit=0,
                                    unsigned end_bit=sizeof(Key)*8) {
#ifdef GPUCC_USE_HIP
    return rocprim::radix_sort_pairs(scratch,bytes,keys_in,keys_out,vals_in,vals_out,count,begin_bit,end_bit);
#else
    return cub::DeviceRadixSort::SortPairs(scratch,bytes,keys_in,keys_out,vals_in,vals_out,count,begin_bit,end_bit);
#endif
}
}
