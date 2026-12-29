#include "../src/gpu_arch_d_primitives.cuh"
#include "../src/gpu_arch_d_hip_compat.cuh"
#include "../src/gpu_x86_enc.cuh"
#include "../src/gpu_types.cuh"
#include "../src/gpu_decl_pass.cuh"
#define GPUCC_ARCH_D_ONLY 1
#include "../src/gpu_func_codegen.cuh"
#include "../src/gpu_ir.cuh"
#include "../src/gpu_elf.cuh"
#include <cstring>

// Stage 4.8a isolated fixture copy of the production declaration kernel.
// Keep this identical to src/arch_d.cu until the full HIP host driver is available.
__global__ __launch_bounds__(32, 7) void k_arch_d_decl_pass(
    TokenStreamSoA ts,
    TuDesc* __restrict__ d_tus,
    const uint32_t* __restrict__ d_tu_order,
    uint32_t num_tus,
    uint32_t* __restrict__ d_next_tu,
    TuEnv* __restrict__ d_envs,
    FuncJob* __restrict__ d_raw_jobs,
    uint32_t max_jobs_per_tu,
    uint32_t* __restrict__ d_tu_func_counts,
    DeclScratch* __restrict__ d_decl_scratches,
    DeferredFuncDecl* __restrict__ d_deferred,
    uint32_t* __restrict__ d_deferred_cnt,
    uint32_t max_deferred,
    DeferredStructDef* __restrict__ d_def_structs,
    uint32_t* __restrict__ d_def_struct_cnt,
    uint32_t max_def_structs,
    uint32_t* __restrict__ d_trace = nullptr,
    DeferredGlobalInit* __restrict__ d_def_inits = nullptr,
    uint32_t* __restrict__ d_def_init_cnt = nullptr,
    uint32_t max_def_inits = 0,
    const int32_t* __restrict__ d_tu_giant_idx = nullptr,
    const PreDeclItem* __restrict__ d_pre_items = nullptr,
    const uint32_t* __restrict__ d_pre_cnts = nullptr)
{
    __shared__ DeclHotCache s_hot;
    __shared__ WarpDeclSmem s_ws;
    __shared__ uint32_t     s_slot;
    uint32_t wid  = blockIdx.x;
    uint32_t lane = threadIdx.x;
    DeclScratch* my_dscr = &d_decl_scratches[wid];
    while (true) {
        if (lane == 0) s_slot = atomicAdd(d_next_tu, 1u);
        __syncwarp();
        uint32_t slot = s_slot;
        if (slot >= num_tus) break;
        uint32_t tu = d_tu_order ? d_tu_order[slot] : slot;
        uint64_t t0 = (lane == 0 && d_trace) ? clock64() : 0ULL;
        // 32-lane parallel SMEM hot-cache clear (~12 cycles!)
        for (uint32_t i = lane; i < DHC_SYM_CAP; i += 32u) s_hot.sym_meta[i] = 0u;
        for (uint32_t i = lane; i < DHC_TAG_CAP; i += 32u) s_hot.tag_len[i]  = 0u;
        __syncwarp();
        uint32_t init_jobs = 0;
        uint32_t cnt = 0;
        if (lane == 0) {
            d_envs[tu].hot_cache = &s_hot;
            init_jobs = d_tu_func_counts[tu];
            cnt = init_jobs;
        }
        int32_t gidx = (d_tu_giant_idx && d_pre_items && d_pre_cnts) ? d_tu_giant_idx[tu] : -1;
        const PreDeclItem* my_pre = (gidx >= 0) ? (d_pre_items + (size_t)gidx * GIANT_W * MAX_PRE_PER_CHUNK) : nullptr;
        const uint32_t*    my_pc  = (gidx >= 0) ? (d_pre_cnts  + (size_t)gidx * GIANT_W) : nullptr;
        uint32_t stats3a[3] = {0u, 0u, 0u};
        run_tu_decl_pass_dev_warp(
            ts, d_tus[tu], d_envs[tu], d_raw_jobs + (size_t)tu * max_jobs_per_tu,
            max_jobs_per_tu, cnt, my_dscr, init_jobs, s_ws,
            d_deferred, d_deferred_cnt, max_deferred,
            d_def_structs, d_def_struct_cnt, max_def_structs,
            d_def_inits, d_def_init_cnt, max_def_inits,
            d_trace ? stats3a : nullptr, my_pre, my_pc);
        if (lane == 0) {
            d_envs[tu].hot_cache = nullptr;
            d_tu_func_counts[tu] = cnt;
            d_tus[tu].func_count = cnt;
            if (d_trace) {
                uint32_t kclk = (uint32_t)((clock64() - t0) >> 10);
                if (kclk > atomicMax(d_trace + 0, kclk)) {
                    d_trace[1] = tu;
                    d_trace[2] = d_tus[tu].tok_count;
                    d_trace[3] = stats3a[0];
                    d_trace[4] = stats3a[1];
                    d_trace[5] = stats3a[2];
                }
            }
        }
        __syncwarp();
    }
}


// Matches the production trace record ABI; tracing is disabled in this fixture.
struct ParseTraceRec {
    uint32_t max_kclk;
    uint32_t tu_id;
    uint32_t tok_len;
    uint32_t ir_len;
    uint32_t sym_id;
    uint32_t pad;
    FuncProf prof;
};

template <bool ENABLE_ASM, bool KERNEL_MODEL>
__global__ __launch_bounds__(64, 10) void k_arch_d_parse_to_ir(
    TokenStreamSoA ts,
    TokenStreamSoA pch_ts,
    TuEnv* __restrict__ d_envs,
    FuncJob* __restrict__ d_jobs,
    const uint32_t* __restrict__ d_sorted_job_idx,
    uint32_t num_jobs,
    uint32_t* __restrict__ d_next_job,
    FuncScratch* __restrict__ d_scratches,
    IrOp* __restrict__ d_ir_arena,
    uint32_t* __restrict__ d_ir_bump,
    uint32_t ir_arena_cap,
    IrFuncMeta* __restrict__ d_meta,
    uint32_t sm_cnt,
    uint32_t* __restrict__ d_sm_heavy,
    uint32_t* __restrict__ d_heavy_armed,
    uint32_t par_phase, // 0=skeletons, 1=chunks+bulk, 2=fallback
    ParFuncDesc* __restrict__ d_par_funcs,
    uint32_t n_par_funcs,
    ParChunkResult* __restrict__ d_par_chunks,
    uint32_t n_par_chunks,
    uint32_t* __restrict__ d_job_par_id,
    const uint32_t* __restrict__ d_solo_ids,
    uint32_t n_solo_total,
    uint32_t n_solo_cap,
    uint32_t solo_drain_lim,
    const uint32_t* __restrict__ d_fallback_jids,
    uint32_t n_fallback,
    uint32_t* __restrict__ d_par_sched, // [0]=skel_next [1]=skel_done [2..17]=skel_ready_mask[16] [18]=fb_next [32..32+PAR_MAX_FUNCS-1]=pf_chunk_next
    DeferredLocalStaticInit* __restrict__ d_def_static,
    uint32_t* __restrict__ d_def_static_cnt,
    uint32_t lpw = 1u,
    uint32_t use_cas_claim = 0u,
    ParseTraceRec* __restrict__ d_trace = nullptr)
{
    uint32_t lane = threadIdx.x & 31u;
    uint32_t w_in_blk = threadIdx.x >> 5;
    uint32_t warps_per_blk = (blockDim.x >= 64u) ? (blockDim.x >> 5) : 1u;
    uint32_t wid = blockIdx.x * warps_per_blk + w_in_blk;
    if (par_phase == 0u && wid >= n_par_funcs) return;
    // SMEM-resident hot parser state (~5.0 KB/block -> 50 KB at 10 blks/SM inside 64 KB SMEM carveout -> occ=10 + 64 KB L1D!)
    // Eliminates 32-lane interleaved local-memory L1D thrashing for FuncCompilerT, local_hash[256], sym_cache[32], and field_cache[16]!
    __shared__ alignas(16) uint8_t s_fc_raw[2][sizeof(FuncCompilerT<X64IrRec, ENABLE_ASM, KERNEL_MODEL>)];
    __shared__ int16_t         s_local_hash[2][256];
    __shared__ SymCacheEntry   s_sym_cache[2][32];
    __shared__ FieldCacheEntry s_field_cache[2][16];
    (void)lpw;
    // 32-lane warp-parallel ONCE-per-worker init (~8 cycles in SMEM + ~8 cycles in VRAM!)
    FuncScratch* my_sc = &d_scratches[wid];
    for (uint32_t i = lane; i < 256u; i += 32u) {
        s_local_hash[w_in_blk][i] = -1;
        my_sc->const_memo[i].epoch = 0u;
    }
    s_sym_cache[w_in_blk][lane].epoch = 0u;
    if (lane < 16u) s_field_cache[w_in_blk][lane].pad = 0u;
    if (lane == 0u) {
        my_sc->memo_epoch  = 1u;
        my_sc->cache_epoch = 1u;
    }
    __syncwarp();
    if (lane != 0u) return;
    FuncCompilerT<X64IrRec, ENABLE_ASM, KERNEL_MODEL>& fc =
        *reinterpret_cast<FuncCompilerT<X64IrRec, ENABLE_ASM, KERNEL_MODEL>*>(s_fc_raw[w_in_blk]);
    FuncProf& local_prof = my_sc->prof_buf;

    auto run_full_func = [&](uint32_t jid, ParFuncDesc* pdesc) {
        uint64_t t0 = d_trace ? clock64() : 0ULL;
        if (d_trace) local_prof = {};
        FuncJob& fj = d_jobs[jid];

        uint32_t est_ir = fj.tok_len * 6u + 1536u;
        if (est_ir > 512 * 1024u) est_ir = 512 * 1024u;
        uint32_t ir_off = atomicAdd(d_ir_bump, est_ir);
        if (ir_off + est_ir > ir_arena_cap) {
            fj.error_code = -99;
            d_meta[jid] = {0, 0, 0, 0};
            if (pdesc) pdesc->skel_ok = 0;
            return;
        }

        my_sc->dscr.field_sp = 0;
        my_sc->dscr.param_sp = 0;
        my_sc->if_jmp_sp     = 0;

        bool in_pch = ((fj.func_flags & 256u) != 0) && (pch_ts.d_src != nullptr);
        fc = {};
        fc.cur = {in_pch ? &pch_ts : &ts, fj.body_start, fj.body_end + 1, &my_sc->dscr};
        fc.wave_ts = &ts;
        fc.pch_ts  = pch_ts.d_src ? &pch_ts : nullptr;
        fc.env = &d_envs[fj.tu_id];
        fc.a   = {d_ir_arena + ir_off, 0, est_ir, 0, false};
        fc.sc  = my_sc;
        fc.local_hash_ptr   = s_local_hash[w_in_blk];
        fc.sym_cache_ptr    = s_sym_cache[w_in_blk];
        fc.sym_cache_mask   = 31u;
        fc.field_cache_ptr  = s_field_cache[w_in_blk];
        fc.field_cache_mask = 15u;
        fc.func_sym_id  = fj.sym_id;
        fc.func_type_id = fj.type_id;
        fc.tu_id        = fj.tu_id;
        fc.prof         = d_trace ? &local_prof : nullptr;
        fc.par_desc     = pdesc;
        fc.d_def_static     = d_def_static;
        fc.d_def_static_cnt = d_def_static_cnt;

        fc.compile_function();

        uint32_t actual_ir = (fc.a.pos <= est_ir) ? fc.a.pos : est_ir;
        if (pdesc) pdesc->skel_ir_off = ir_off;
        d_meta[jid] = {ir_off, actual_ir, 0, 0};
        fj.error_code = fc.a.overflow ? -98 : fc.err_code;
        if (d_trace) {
            uint32_t kclk = (uint32_t)((clock64() - t0) >> 10);
            if (kclk > atomicMax(&d_trace->max_kclk, kclk)) {
                d_trace->tu_id = fj.tu_id;
                d_trace->tok_len = fj.tok_len;
                d_trace->ir_len = actual_ir;
                d_trace->sym_id = fj.sym_id;
                d_trace->prof = local_prof;
            }
        }
    };

    auto run_par_chunk = [&](uint32_t cid) {
        ParChunkResult& cr = d_par_chunks[cid];
        const ParFuncDesc& pd = d_par_funcs[cr.par_fid & 0x7FFFFFFFu];
        if (!pd.skel_ok) {
            cr.abort_flag = 0;
            cr.ir_len = 0;
            return;
        }
        uint64_t t0 = d_trace ? clock64() : 0ULL;
        if (d_trace) local_prof = {};
        const FuncJob& fj = d_jobs[pd.jid];
        uint32_t c_tlen = (cr.tok_end > cr.tok_start) ? (cr.tok_end - cr.tok_start) : 1u;
        uint32_t est_ir = c_tlen * 6u + 1536u;
        if (est_ir > 256 * 1024u) est_ir = 256 * 1024u;
        uint32_t ir_off = atomicAdd(d_ir_bump, est_ir);
        if (ir_off + est_ir > ir_arena_cap) {
            cr.abort_flag = 1u;
            cr.err_code   = -99;
            return;
        }
        cr.ir_off = ir_off;
        my_sc->dscr.field_sp = 0;
        my_sc->dscr.param_sp = 0;
        my_sc->if_jmp_sp     = 0;

        bool in_pch = ((fj.func_flags & 256u) != 0) && (pch_ts.d_src != nullptr);
        fc = {};
        fc.cur = {in_pch ? &pch_ts : &ts, cr.tok_start, cr.tok_end, &my_sc->dscr};
        fc.wave_ts = &ts;
        fc.pch_ts  = pch_ts.d_src ? &pch_ts : nullptr;
        fc.env = &d_envs[fj.tu_id];
        fc.a   = {d_ir_arena + ir_off, 0, est_ir, 0, false};
        fc.sc  = my_sc;
        fc.local_hash_ptr   = s_local_hash[w_in_blk];
        fc.sym_cache_ptr    = s_sym_cache[w_in_blk];
        fc.sym_cache_mask   = 31u;
        fc.field_cache_ptr  = s_field_cache[w_in_blk];
        fc.field_cache_mask = 15u;
        fc.func_sym_id  = fj.sym_id;
        fc.func_type_id = fj.type_id;
        fc.tu_id        = fj.tu_id;
        fc.prof         = d_trace ? &local_prof : nullptr;
        fc.d_def_static     = d_def_static;
        fc.d_def_static_cnt = d_def_static_cnt;

        fc.compile_par_chunk(pd, cr);

        if (d_trace) {
            uint32_t kclk = (uint32_t)((clock64() - t0) >> 10);
            if (kclk > atomicMax(&d_trace->max_kclk, kclk)) {
                d_trace->tu_id = fj.tu_id;
                d_trace->tok_len = c_tlen;
                d_trace->ir_len = cr.ir_len;
                d_trace->sym_id = fj.sym_id;
                d_trace->prof = local_prof;
            }
        }
    };

    auto run_solo_item = [&](uint32_t packed) {
        if (packed & 0x80000000u) run_par_chunk(packed & 0x7FFFFFFFu);
        else run_full_func(packed, nullptr);
    };

    auto run_skel = [&](uint32_t pf) {
        ParFuncDesc& pd = d_par_funcs[pf];
        run_full_func(pd.jid, &pd);
        __threadfence();
        if (pd.skel_ok && pd.num_chunks > 0u) {
            atomicOr(&d_par_sched[2u + (pf >> 5)], 1u << (pf & 31u));
            __threadfence();
        }
        atomicAdd(&d_par_sched[1u], 1u);
    };

    // Phase 0: Legacy standalone skeleton phase (unused when fused in Phase 1!)
    if (par_phase == 0u) {
        if (wid >= n_par_funcs) return;
        ParFuncDesc& pd = d_par_funcs[wid];
        run_full_func(pd.jid, &pd);
        return;
    }

    // Phase 2: Work-stealing fallback for aborted split funcs OR ICF fallback funcs!
    if (par_phase == 2u) {
        while (true) {
            uint32_t fi = atomicAdd(&d_par_sched[18u], 1u);
            if (fi >= n_fallback) break;
            run_full_func(d_fallback_jids[fi], nullptr);
        }
        return;
    }

    // Phase 1: FUSED Skeletons + Solo-SM Heavy Funcs + Dynamic Chunks + Bulk across ALL 82 SMs AT t=0!
    // Eliminates the entire serial `skel` barrier (~7-10ms/wave)!
    uint32_t smid = 0u;
#ifdef GPUCC_USE_HIP
    // gfx900 HW_ID: SIMD_ID[1:0], CU_ID[11:8], SH_ID[12], SE_ID[14:13].
    // Distinguish CUs across shader arrays/engines (128 possible slots).
    // Scheduler behavior on gfx900 still requires dedicated runtime validation.
    uint32_t hwid = 0u;
    asm volatile("s_getreg_b32 %0, hwreg(HW_REG_HW_ID)" : "=s"(hwid));
    smid = ((hwid >> 8) & 0xFu) |
           (((hwid >> 12) & 0x1u) << 4) |
           (((hwid >> 13) & 0x3u) << 5);
#else
    asm("mov.u32 %0, %%smid;" : "=r"(smid));
#endif
    smid &= 127u;

    uint32_t* d_sm_owner = d_sm_heavy ? (d_sm_heavy + 132) : nullptr;
    bool is_sm_primary = (!d_sm_owner) ? true : (atomicCAS(&d_sm_owner[smid], 0u, 1u) == 0u);
    const uint32_t total_top = n_par_funcs + n_solo_total;
    const uint32_t drain_lim = (n_solo_cap > 0u && solo_drain_lim < n_solo_total) ? solo_drain_lim : ((n_solo_cap > 0u) ? n_solo_total : 0u);

    if (n_solo_cap > 0u && total_top > 0u && d_sm_heavy && d_heavy_armed) {
        if (is_sm_primary) {
            uint32_t h = atomicAdd(&d_heavy_armed[1], 1u);
            if (h < n_solo_cap) {
                atomicAdd(&d_sm_heavy[smid], 1u);
                __threadfence();
                atomicAdd(&d_heavy_armed[0], 1u);
                // ADAPTIVE SOLO-SM DRAIN: run top skeletons + top `drain_lim` unsplit heavy functions
                // at 1 warp/SM (ZERO SM contention -> 4x faster per straggler!), then release SM back to bulk!
                uint32_t skel_solo_cap = (n_par_funcs > 0u) ? ((n_par_funcs < (n_solo_cap >> 2)) ? n_par_funcs : (n_solo_cap >> 2)) : 0u;
                if (skel_solo_cap == 0u && n_par_funcs > 0u) skel_solo_cap = 1u;
                if (h < skel_solo_cap) {
                    uint32_t ord_pf = atomicAdd(&d_par_sched[0u], 1u);
                    if (ord_pf < n_par_funcs) run_skel(d_par_sched[32u + PAR_MAX_FUNCS + ord_pf]);
                }
                while (true) {
                    uint32_t si = atomicAdd(&d_heavy_armed[2], 1u);
                    if (si >= drain_lim) break;
                    run_solo_item(d_solo_ids[si]);
                }
                atomicSub(&d_sm_heavy[smid], 1u);
                __threadfence();
            }
        } else {
            uint64_t w0 = clock64();
            while (*((volatile uint32_t*)&d_heavy_armed[0]) < n_solo_cap && (clock64() - w0) < 131072ULL) {}
        }
    }

    const uint32_t n_arm = (total_top == 0u) ? ((num_jobs < 24u) ? num_jobs : 24u) : 0u;
    if (!is_sm_primary && d_sm_heavy && d_heavy_armed && n_arm > 0u) {
        uint64_t w0 = clock64();
        while (*((volatile uint32_t*)d_heavy_armed) < n_arm && (clock64() - w0) < 65536ULL) {}
    }

    const uint32_t rem_solo = (n_solo_total > drain_lim) ? (n_solo_total - drain_lim) : 0u;
    bool first_primary = is_sm_primary;
    while (true) {
        if (!is_sm_primary && d_sm_heavy && *((volatile uint32_t*)&d_sm_heavy[smid]) != 0u) {
            if (*((volatile uint32_t*)d_next_job) >= num_jobs &&
                *((volatile uint32_t*)&d_par_sched[1u]) >= n_par_funcs &&
                *((volatile uint32_t*)&d_heavy_armed[3]) >= rem_solo) {
                uint32_t any_m = 0u;
                for (uint32_t w = 0u; w < (PAR_MAX_FUNCS >> 5); w++) any_m |= *((volatile uint32_t*)&d_par_sched[2u + w]);
                if (!any_m) break;
            }
            __nanosleep(4096u);
            continue;
        }
        // 1. Drain remaining skeletons immediately across all active SMs!
        if (n_par_funcs > 0u && *((volatile uint32_t*)&d_par_sched[0u]) < n_par_funcs) {
            uint32_t ord_pf = atomicAdd(&d_par_sched[0u], 1u);
            if (ord_pf < n_par_funcs) {
                uint32_t pf = d_par_sched[32u + PAR_MAX_FUNCS + ord_pf];
                run_skel(pf);
                continue;
            }
        }
        // 2. Claim any ready parallel chunks from finished skeletons (~8 cycles check!)
        if (n_par_chunks > 0u) {
            uint32_t claimed_cid = UINT32_MAX;
            for (uint32_t w = 0u; w < (PAR_MAX_FUNCS >> 5); w++) {
                uint32_t m = *((volatile uint32_t*)&d_par_sched[2u + w]);
                if (!m) continue;
                uint32_t b = (uint32_t)(__ffs((int)m) - 1);
                uint32_t pf = (w << 5) | b;
                uint32_t c = atomicAdd(&d_par_sched[32u + pf], 1u);
                uint32_t nc = d_par_funcs[pf].num_chunks;
                if (c < nc) {
                    claimed_cid = d_par_funcs[pf].chunk_base + c;
                    if (c + 1u >= nc) atomicAnd(&d_par_sched[2u + w], ~(1u << b));
                    break;
                } else {
                    atomicAnd(&d_par_sched[2u + w], ~(1u << b));
                }
            }
            if (claimed_cid != UINT32_MAX) {
                run_par_chunk(claimed_cid);
                continue;
            }
        }
        // 3. Drain remaining heavy unsplit solo items [drain_lim .. n_solo_total)!
        if (rem_solo > 0u && d_heavy_armed && *((volatile uint32_t*)&d_heavy_armed[3]) < rem_solo) {
            uint32_t h2 = atomicAdd(&d_heavy_armed[3], 1u);
            if (h2 < rem_solo) {
                run_solo_item(d_solo_ids[drain_lim + h2]);
                continue;
            }
        }
        // 4. Bulk functions!
        uint32_t fslot = atomicAdd(d_next_job, 1u);
        if (fslot >= num_jobs) {
            // Check if all skeletons finished AND all ready chunks drained
            if (*((volatile uint32_t*)&d_par_sched[1u]) >= n_par_funcs &&
                (!d_heavy_armed || *((volatile uint32_t*)&d_heavy_armed[3]) >= rem_solo)) {
                uint32_t any_m = 0u;
                for (uint32_t w = 0u; w < (PAR_MAX_FUNCS >> 5); w++) any_m |= *((volatile uint32_t*)&d_par_sched[2u + w]);
                if (!any_m) break;
                continue; // grab remaining chunk right away!
            }
            __nanosleep(2048u);
            continue;
        }

        bool is_first_arm = (first_primary && fslot < n_arm);
        first_primary = false;

        uint32_t jid = d_sorted_job_idx ? d_sorted_job_idx[fslot] : fslot;
        if (d_job_par_id) {
            if (use_cas_claim) {
                if (*((volatile uint32_t*)&d_job_par_id[jid]) != UINT32_MAX ||
                    atomicCAS(&d_job_par_id[jid], UINT32_MAX, 0xFFFFFFFBu) != UINT32_MAX) {
                    if (is_first_arm && d_heavy_armed) atomicAdd(d_heavy_armed, 1u);
                    continue;
                }
            } else if (d_job_par_id[jid] != UINT32_MAX) {
                if (is_first_arm && d_heavy_armed) atomicAdd(d_heavy_armed, 1u);
                continue;
            }
        }
        FuncJob& fj = d_jobs[jid];
        bool is_heavy = (is_sm_primary && d_sm_heavy != nullptr && total_top == 0u && fslot < 24u && fj.tok_len >= 4000u);
        if (is_heavy) {
            atomicAdd(&d_sm_heavy[smid], 1u);
            __threadfence();
        }
        if (is_first_arm && d_heavy_armed) atomicAdd(d_heavy_armed, 1u);

        run_full_func(jid, nullptr);
        if (is_heavy) atomicSub(&d_sm_heavy[smid], 1u);
    }
}

#include "../src/host_vfs.hpp"
#include "../src/gpu_preprocess.cuh"
#include "../src/gpu_lexer.cuh"
#include "../src/gpu_struct_index.cuh"
#include <cstdio>
#include <fstream>
#include <string>
#include <vector>

int main() {
    namespace rt = gpu_runtime;
    GPU_CHECK(rt::set_device(0));
    const std::string path = "/tmp/gpucc-gfx900-stage48d-call.c";
    {
        std::ofstream f(path);
        if (!f) { std::fprintf(stderr, "FAIL: cannot write fixture\n"); return 4; }
        f << "int helper(void) { return 40; }\nint answer(void) { return helper(); }\n";
    }
    HostVfsBuilder builder;
    GpuVfs vfs{};
    auto ids = builder.build_and_upload({path}, {}, "", {}, vfs, {}, true);
    if (ids.size() != 1) { std::fprintf(stderr, "FAIL: VFS ids\n"); HostVfsBuilder::free_gpu(vfs); return 4; }
    TuDesc tu{}; tu.tu_id = 0; tu.vfs_file_id = ids[0];
    TuDesc* dtu = nullptr;
    GPU_CHECK(rt::allocate(&dtu, sizeof(tu)));
    GPU_CHECK(rt::copy(dtu, &tu, sizeof(tu), rt::host_to_device));
    TokenStreamSoA ts{};
    double pp=0, dfa=0, tok=0, idx=0;
    run_gpu_preprocessor(vfs, dtu, 1, ts, pp, false, nullptr);
    GPU_CHECK(rt::copy(&tu, dtu, sizeof(tu), rt::device_to_host));
    bool ok = tu.error_code == 0 && tu.pp_len > 1 &&
              uint64_t(tu.pp_off) + tu.pp_len <= ts.src_size;
    std::vector<char> src;
    if (ok) {
        src.resize(ts.src_size);
        GPU_CHECK(rt::copy(src.data(), ts.d_src, src.size(), rt::device_to_host));
        std::string pp_text(src.data()+tu.pp_off, tu.pp_len);
        ok = pp_text.back() == '\0' &&
             pp_text.find("return helper();") != std::string::npos;
    }
    if (!ok) {
        std::fprintf(stderr, "FAIL: preprocess err=%d off=%u len=%u size=%u\n",
                     tu.error_code, tu.pp_off, tu.pp_len, ts.src_size);
    } else {
        run_gpu_data_parallel_lexer(ts, dtu, 1, dfa, tok);
        run_gpu_structural_indexer(ts, dtu, 1, idx);
        GPU_CHECK(rt::copy(&tu, dtu, sizeof(tu), rt::device_to_host));
        const uint32_t n = ts.total_tokens;
        ok = n > 0 && tu.error_code == 0 && tu.tok_count == n;
        if(!ok) std::fprintf(stderr,"FAIL: frontend tokens=%u error=%d\\n",n,tu.error_code);
    }
    if (ok) {
        TuEnv env{};
        TypeRec *types=nullptr; FieldRec *fields=nullptr;
        FuncParamRec *params=nullptr; SymRec *syms=nullptr;
        int32_t *shash=nullptr,*thash=nullptr;
        uint8_t *rodata=nullptr,*data=nullptr;
        RelocRec *data_relocs=nullptr;
        char *synth=nullptr,*asm_text=nullptr;
        CustomSecRec *csecs=nullptr; CustomDataItem *cdata=nullptr;
        TuEnv *denv=nullptr; FuncJob *jobs=nullptr;
        DeclScratch *scratch=nullptr;
        DeferredFuncDecl *deferred=nullptr;
        DeferredStructDef *defstructs=nullptr;
        DeferredGlobalInit *definits=nullptr;
        uint32_t *fcnt=nullptr,*bumps=nullptr;
#define A(p,n) GPU_CHECK(rt::allocate(&(p),(n)))
        A(types,sizeof(TypeRec)*8192); A(fields,sizeof(FieldRec)*16384);
        A(params,sizeof(FuncParamRec)*16384); A(syms,sizeof(SymRec)*8192);
        A(shash,sizeof(int32_t)*TU_SYM_HASH_CAP);
        A(thash,sizeof(int32_t)*TU_SYM_HASH_CAP);
        A(rodata,256*1024); A(data,640*1024);
        A(data_relocs,sizeof(RelocRec)*4096);
        A(synth,64*1024); A(asm_text,16*1024);
        A(csecs,sizeof(CustomSecRec)*MAX_CUSTOM_SECS_TU);
        A(cdata,sizeof(CustomDataItem)*MAX_CDATA_ITEMS_TU);
        A(denv,sizeof(TuEnv)); A(jobs,sizeof(FuncJob)*4096);
        A(scratch,sizeof(DeclScratch));
        A(deferred,sizeof(DeferredFuncDecl)*128);
        A(defstructs,sizeof(DeferredStructDef)*128);
        A(definits,sizeof(DeferredGlobalInit)*128);
        A(fcnt,sizeof(uint32_t)); A(bumps,sizeof(uint32_t)*3);
#undef A
        GPU_CHECK(rt::clear(shash,0xFF,sizeof(int32_t)*TU_SYM_HASH_CAP));
        GPU_CHECK(rt::clear(thash,0xFF,sizeof(int32_t)*TU_SYM_HASH_CAP));
        GPU_CHECK(rt::clear(syms,0,sizeof(SymRec)*8192));
        GPU_CHECK(rt::clear(data,0,640*1024));
        GPU_CHECK(rt::clear(fcnt,0,sizeof(uint32_t)));
        GPU_CHECK(rt::clear(bumps,0,sizeof(uint32_t)*3));
        env.types=types; env.max_types=8192;
        env.fields=fields; env.max_fields=16384;
        env.params=params; env.max_params=16384;
        env.syms=syms; env.max_syms=8192;
        env.sym_hash=shash; env.tag_hash=thash;
        env.rodata=rodata; env.rodata_cap=256*1024;
        env.data=data; env.data_cap=640*1024;
        env.data_relocs=data_relocs; env.max_data_relocs=4096;
        env.synth_names=synth; env.synth_cap=64*1024;
        env.single_threaded=1;
        env.custom_secs=csecs; env.max_custom_secs=MAX_CUSTOM_SECS_TU;
        env.cdata_items=cdata; env.max_cdata_items=MAX_CDATA_ITEMS_TU;
        env.asm_text=asm_text; env.asm_text_cap=16*1024;
        env.wave_src=ts.d_src;
        GPU_CHECK(rt::copy(denv,&env,sizeof(env),rt::host_to_device));
        hipLaunchKernelGGL(k_arch_d_decl_pass,dim3(1),dim3(32),0,0,
            ts,dtu,nullptr,1,bumps,denv,jobs,4096,fcnt,scratch,
            deferred,bumps+1,128,defstructs,bumps+2,128);
        GPU_CHECK(rt::last_error()); GPU_CHECK(rt::synchronize());
        GPU_CHECK(rt::copy(&env,denv,sizeof(env),rt::device_to_host));
        uint32_t count=0;
        GPU_CHECK(rt::copy(&count,fcnt,sizeof(count),rt::device_to_host));
        FuncJob job{};
        FuncJob host_jobs[2]{};
        if(count==2) {
            GPU_CHECK(rt::copy(host_jobs,jobs,sizeof(host_jobs),rt::device_to_host));
            job=host_jobs[0];
        }
        SymRec sym{};
        if(env.num_syms>0 && env.num_syms<=8192)
            GPU_CHECK(rt::copy(&sym,syms+job.sym_id,sizeof(sym),rt::device_to_host));
        ok=count==2 && env.num_syms>=2 && job.sym_id<env.num_syms &&
           sym.kind==SYM_FUNC && sym.is_defined && sym.section==SEC_TEXT;
        if(ok) std::printf("PASS: Stage 4.8a declaration jobs=%u syms=%u\\n",count,env.num_syms);
        if (ok) {
            // Validate declaration-created function type IDs before dereferencing
            // them in the production call parser.
            std::vector<SymRec> hs(env.num_syms);
            std::vector<TypeRec> ht(env.num_types);
            GPU_CHECK(rt::copy(hs.data(),syms,hs.size()*sizeof(SymRec),rt::device_to_host));
            if(!ht.empty()) GPU_CHECK(rt::copy(ht.data(),types,ht.size()*sizeof(TypeRec),rt::device_to_host));
            for(uint32_t j=0;j<2;j++) {
                const FuncJob& fj=host_jobs[j];
                std::printf("TRACE: job=%u sym=%u type=%u body=[%u,%u] tokens=%u\\n",
                    j,fj.sym_id,fj.type_id,fj.body_start,fj.body_end,fj.tok_len);
            }
            for(uint32_t i=0;i<env.num_syms;i++) {
                const SymRec& sr=hs[i];
                std::printf("TRACE: sym=%u kind=%u defined=%u type=%u name_off=%u len=%u\\n",
                    i,sr.kind,sr.is_defined,sr.type_id,sr.name_off,sr.name_len);
                if(sr.kind==SYM_FUNC && (sr.type_id>=env.num_types ||
                   ht[sr.type_id].kind!=TY_FUNC)) {
                    std::fprintf(stderr,"FAIL: invalid function type for symbol %u\\n",i);
                    ok=false;
                }
            }
            std::fflush(stdout);
        }
        if (ok) {
            FuncScratch *fs=nullptr;
            IrOp *ir=nullptr; IrFuncMeta *meta=nullptr;
            uint32_t *irb=nullptr,*sched=nullptr,*fallback=nullptr;
            DeferredLocalStaticInit *statics=nullptr;
            uint32_t *static_cnt=nullptr;
#define PA(p,n) GPU_CHECK(rt::allocate(&(p),(n)))
            PA(fs,sizeof(FuncScratch)*2); PA(ir,sizeof(IrOp)*8192);
            PA(meta,sizeof(IrFuncMeta)*2); PA(irb,sizeof(uint32_t));
            PA(sched,sizeof(uint32_t)*64); PA(fallback,sizeof(uint32_t)*2);
            PA(statics,sizeof(DeferredLocalStaticInit)*16);
            PA(static_cnt,sizeof(uint32_t));
#undef PA
            const uint32_t zero=0;
            GPU_CHECK(rt::clear(irb,0,sizeof(uint32_t)));
            GPU_CHECK(rt::clear(sched,0,sizeof(uint32_t)*64));
            GPU_CHECK(rt::clear(static_cnt,0,sizeof(uint32_t)));
            // Diagnostic: serialize the two parser jobs to isolate per-function
            // parsing from cross-warp execution and scratch interactions.
            TokenStreamSoA empty_pch{};
            for (uint32_t pass=0; pass<2; ++pass) {
                const uint32_t jid = 1u - pass;
                GPU_CHECK(rt::clear(sched,0,sizeof(uint32_t)*64));
                GPU_CHECK(rt::copy(fallback,&jid,sizeof(jid),rt::host_to_device));
                std::printf("TRACE: parsing job %u\\n",jid);
                std::fflush(stdout);
                hipLaunchKernelGGL((k_arch_d_parse_to_ir<false,false>),dim3(1),dim3(64),0,0,
                    ts,empty_pch,denv,jobs,nullptr,2,nullptr,fs,
                    ir,irb,8192,meta,1,nullptr,nullptr,2u,
                    nullptr,0,nullptr,0,nullptr,nullptr,1,0,0,
                    fallback,1,sched,statics,static_cnt);
                GPU_CHECK(rt::last_error());
                GPU_CHECK(rt::synchronize());
            }
            IrFuncMeta ims[2]{};
            GPU_CHECK(rt::copy(ims,meta,sizeof(ims),rt::device_to_host));
            GPU_CHECK(rt::copy(host_jobs,jobs,sizeof(host_jobs),rt::device_to_host));
            IrFuncMeta im=ims[0];
            ok=true;
            for(int j=0;j<2;j++) ok=ok && host_jobs[j].error_code==0 &&
                ims[j].ir_len>0 && ims[j].ir_off+ims[j].ir_len<=8192;
            if(ok) std::printf("PASS: Stage 4.8b general parser produced %u IR ops\\n",im.ir_len);
            else std::fprintf(stderr,"FAIL: Stage 4.8b parser err=%d ir_off=%u ir_len=%u\\n",
                job.error_code,im.ir_off,im.ir_len);
            if (ok) {
                // Stage 4.8c: lower parser-generated IR, never substitute handcrafted ops.
                uint32_t *next=nullptr,*pos=nullptr,*cbump=nullptr,*rbump=nullptr;
                uint32_t *sizes=nullptr,*offs=nullptr,*symmap=nullptr;
                uint8_t *code=nullptr,*elf=nullptr;
                RelocRec *rel=nullptr;
                ElfOutputDesc *out=nullptr;
#define EA(p,n) GPU_CHECK(rt::allocate(&(p),(n)))
                EA(next,sizeof(uint32_t)); EA(pos,sizeof(uint32_t)*8192);
                EA(cbump,sizeof(uint32_t)); EA(rbump,sizeof(uint32_t));
                EA(code,65536); EA(rel,sizeof(RelocRec)*128);
                EA(out,sizeof(ElfOutputDesc)); EA(sizes,sizeof(uint32_t));
                EA(offs,sizeof(uint32_t)); EA(symmap,sizeof(uint32_t)*8192);
                EA(elf,1024*1024);
#undef EA
                GPU_CHECK(rt::clear(next,0,sizeof(uint32_t)));
                GPU_CHECK(rt::clear(cbump,0,sizeof(uint32_t)));
                GPU_CHECK(rt::clear(rbump,0,sizeof(uint32_t)));
                GPU_CHECK(rt::clear(code,0xCC,65536));
                hipLaunchKernelGGL(k_arch_d_lower_x86,dim3(1),dim3(64),0,0,
                    jobs,nullptr,2,next,ir,meta,pos,code,cbump,65536,rel,rbump,128);
                GPU_CHECK(rt::last_error()); GPU_CHECK(rt::synchronize());
                GPU_CHECK(rt::copy(host_jobs,jobs,sizeof(host_jobs),rt::device_to_host));
                job=host_jobs[0];
                ok=true;
                for(int j=0;j<2;j++) ok=ok && host_jobs[j].error_code==0 &&
                    host_jobs[j].code_len>0 && host_jobs[j].code_off+host_jobs[j].code_len<=65536;
                uint32_t reloc_total=0;
                for(int j=0;j<2;j++) reloc_total+=host_jobs[j].reloc_count;
                ok=ok && reloc_total>0;
                if (!ok) std::fprintf(stderr,"FAIL: 4.8c lower err=%d code_len=%u relocs=%u\\n",
                    job.error_code,job.code_len,job.reloc_count);
                if (ok) {
                    // Use the actual frontend token source for symbol names.
                    GPU_CHECK(rt::clear(elf,0,1024*1024));
                    GPU_CHECK(rt::clear(offs,0,sizeof(uint32_t)));
                    hipLaunchKernelGGL(k_elf_layout_tus,dim3(1),dim3(256),0,0,
                        dtu,1,denv,jobs,2,ts.d_src,out,sizes);
                    GPU_CHECK(rt::last_error()); GPU_CHECK(rt::synchronize());
                    uint32_t size=0; ElfOutputDesc desc{};
                    GPU_CHECK(rt::copy(&size,sizes,sizeof(size),rt::device_to_host));
                    GPU_CHECK(rt::copy(&desc,out,sizeof(desc),rt::device_to_host));
                    ok=size>=64 && size<=1024*1024 && size==desc.out_size &&
                        desc.text_size>=job.code_len;
                    if (!ok) std::fprintf(stderr,"FAIL: 4.8c layout size=%u text=%u\\n",
                        size,desc.text_size);
                    if (ok) {
                        hipLaunchKernelGGL(k_elf_emit_tus,dim3(1),dim3(256),0,0,
                            dtu,1,denv,jobs,code,rel,ts.d_src,out,offs,elf,symmap,1,0u);
                        GPU_CHECK(rt::last_error()); GPU_CHECK(rt::synchronize());
                        hipLaunchKernelGGL(k_elf_emit_funcs,dim3(1),dim3(128),0,0,
                            denv,jobs,2,code,rel,out,elf,symmap,1);
                        GPU_CHECK(rt::last_error()); GPU_CHECK(rt::synchronize());
                        std::vector<uint8_t> bytes(size);
                        GPU_CHECK(rt::copy(bytes.data(),elf,size,rt::device_to_host));
                        ok=bytes[0]==0x7f && bytes[1]=='E' && bytes[2]=='L' && bytes[3]=='F';
                        if(ok) {
                            std::FILE* fp=std::fopen("build/arch-d-call-gfx900.o","wb");
                            if(!fp) { std::perror("fopen"); ok=false; }
                            else {
                                size_t n=std::fwrite(bytes.data(),1,size,fp);
                                int close_status=std::fclose(fp);
                                ok=n==size && close_status==0;
                            }
                        }
                        if(ok) std::printf("PASS: 4.8d two-function C source to ELF size=%u code=%u\\n",size,job.code_len);
                        else std::fprintf(stderr,"FAIL: 4.8c ELF write/emission\\n");
                    }
                }
#define ER(p) GPU_CHECK(rt::release(p))
                ER(next);ER(pos);ER(cbump);ER(rbump);ER(code);ER(rel);
                ER(out);ER(sizes);ER(offs);ER(symmap);ER(elf);
#undef ER
            }
#define PR(p) GPU_CHECK(rt::release(p))
            PR(fs);PR(ir);PR(meta);PR(irb);PR(sched);PR(fallback);PR(statics);PR(static_cnt);
#undef PR
        }

        else std::fprintf(stderr,"FAIL: Stage 4.8a jobs=%u syms=%u sym_id=%u kind=%u defined=%u section=%u\\n",
            count,env.num_syms,job.sym_id,sym.kind,sym.is_defined,sym.section);
#define R(p) GPU_CHECK(rt::release(p))
        R(types);R(fields);R(params);R(syms);R(shash);R(thash);
        R(rodata);R(data);R(data_relocs);R(synth);R(asm_text);
        R(csecs);R(cdata);R(denv);R(jobs);R(scratch);
        R(deferred);R(defstructs);R(definits);R(fcnt);R(bumps);
#undef R
    }
    if (ts.d_src) GPU_CHECK(rt::release(ts.d_src));
    if (ts.d_kind) GPU_CHECK(rt::release(ts.d_kind));
    if (ts.d_off) GPU_CHECK(rt::release(ts.d_off));
    if (ts.d_len) GPU_CHECK(rt::release(ts.d_len));
    if (ts.d_val) GPU_CHECK(rt::release(ts.d_val));
    if (ts.d_flags) GPU_CHECK(rt::release(ts.d_flags));
    if (ts.d_match) GPU_CHECK(rt::release(ts.d_match));
    if (ts.d_depth) GPU_CHECK(rt::release(ts.d_depth));
    if (ts.d_line) GPU_CHECK(rt::release(ts.d_line));
    GPU_CHECK(rt::release(dtu));
    HostVfsBuilder::free_gpu(vfs);
    idx_release_cache(); lex_release_cache(); pp_release_cache();
    return ok ? 0 : 4;
}
