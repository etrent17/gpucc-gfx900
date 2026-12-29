#pragma once
#include "gpu_runtime.cuh"
#include "token_kind.cuh"

template <typename KeyT>
__global__ void k_link_matched_braces(
    const KeyT* __restrict__ d_sorted_keys,
    const uint32_t* __restrict__ d_sorted_vals,
    uint32_t num_braces,
    const uint8_t* __restrict__ d_kind,
    uint32_t* __restrict__ d_match)
{
    uint32_t i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i + 1 >= num_braces) return;
    if (d_sorted_keys[i] == d_sorted_keys[i + 1]) {
        uint32_t a = d_sorted_vals[i];
        uint32_t b = d_sorted_vals[i + 1];
        if (d_kind[a] == TK_LBRACE && d_kind[b] == TK_RBRACE) {
            d_match[a] = b;
            d_match[b] = a;
        }
    }
}
