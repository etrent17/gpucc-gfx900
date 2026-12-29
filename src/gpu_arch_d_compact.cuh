#pragma once
#include "gpu_x86_enc.cuh"
#include "gpu_types.cuh"
// Shared production Architecture D compaction and BFS seeding kernel.
// Note: mark internal kernels uniquely to avoid ODR collisions with arch_abc.cu!
// Fused Raw-Job Compaction + Per-TU Exact-Range `d_sym_map` Init + BFS Root Seeding!
// Eliminates 114MB full-cap cudaMemset(d_sym_map), wasted d_sort_keys/vals writes,
// and separate k_reach_seed pass (saving 158MB re-read of d_flat_raw on Linux!).
__global__ void k_compact_and_seed_d(
    const FuncJob* __restrict__ d_raw_jobs,
    const uint32_t* __restrict__ d_tu_counts,
    const uint32_t* __restrict__ d_tu_offsets,
    uint32_t num_tus, uint32_t max_jobs_per_tu,
    uint32_t max_syms_tu,
    TuDesc* __restrict__ d_tus,
    const TuEnv* __restrict__ d_envs,
    FuncJob* __restrict__ d_flat_jobs,
    uint32_t* __restrict__ d_sym_to_job,
    uint32_t* __restrict__ d_job_alive,
    uint32_t* __restrict__ d_bfs_queue,
    uint32_t* __restrict__ d_q_tail)
{
    uint32_t tu = blockIdx.x;
    if (tu >= num_tus) return;
    uint32_t tid  = threadIdx.x;
    uint32_t lane = tid & 31u;

    const TuEnv& env = d_envs[tu];
    uint32_t cnt = d_tu_counts[tu];
    uint32_t dst_base = d_tu_offsets[tu];
    if (tid == 0u) d_tus[tu].func_start = dst_base;

    // 1. Clear ONLY [0 .. env.num_syms) in this TU's sym_to_job slice (vectorized uint4!)
    uint32_t nsyms = (env.num_syms <= max_syms_tu) ? env.num_syms : max_syms_tu;
    uint32_t* my_s2j = d_sym_to_job + (size_t)tu * max_syms_tu;
    uint32_t n4 = nsyms >> 2;
    uint4* s2j4 = (uint4*)my_s2j;
    uint4 ff4 = make_uint4(UINT32_MAX, UINT32_MAX, UINT32_MAX, UINT32_MAX);
    for (uint32_t i = tid; i < n4; i += 256u) s2j4[i] = ff4;
    for (uint32_t i = (n4 << 2) + tid; i < nsyms; i += 256u) my_s2j[i] = UINT32_MAX;
    __syncthreads();

    // 2. Coalesced uint32 raw FuncJob compaction (100% coalesced 128B transactions!)
    const FuncJob* src = d_raw_jobs + (size_t)tu * max_jobs_per_tu;
    uint32_t total_u32 = cnt * (uint32_t)(sizeof(FuncJob) / sizeof(uint32_t));
    const uint32_t* src_u32 = (const uint32_t*)src;
    uint32_t* dst_u32 = (uint32_t*)(d_flat_jobs + dst_base);
    for (uint32_t w = tid; w < total_u32; w += 256u) dst_u32[w] = src_u32[w];

    // 3. Populate sym_to_job + warp-aggregated BFS root push!
    for (uint32_t base = 0u; base < cnt; base += 256u) {
        uint32_t i = base + tid;
        bool alive = false;
        uint32_t gidx = dst_base + i;
        if (i < cnt) {
            uint32_t sym_id = __ldg(&src[i].sym_id);
            uint32_t fflags = __ldg(&src[i].func_flags);
            if (sym_id < nsyms) my_s2j[sym_id] = gidx;
            alive = ((fflags & 1u) == 0u);
            if (!alive && sym_id < nsyms) {
                alive = (__ldg(&env.syms[sym_id].is_referenced) != 0);
            }
            d_job_alive[gidx] = alive ? 1u : 0u;
        }
        uint32_t mask = __ballot_sync(0xFFFFFFFFu, alive);
        if (mask != 0u) {
            uint32_t wbase = 0u;
            if (lane == 0u) wbase = atomicAdd(d_q_tail, (uint32_t)__popc(mask));
            wbase = __shfl_sync(0xFFFFFFFFu, wbase, 0);
            if (alive) {
                uint32_t off = (uint32_t)__popc(mask & ((1u << lane) - 1u));
                d_bfs_queue[wbase + off] = gidx;
            }
        }
    }
}

