#include "../src/gpu_arch_d_primitives.cuh"
#include "../src/gpu_arch_d_hip_compat.cuh"
#include "../src/gpu_x86_enc.cuh"
#include "../src/gpu_types.cuh"
#include "../src/gpu_decl_pass.cuh"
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
    const std::string path = "/tmp/gpucc-gfx900-stage48a.c";
    {
        std::ofstream f(path);
        if (!f) { std::fprintf(stderr, "FAIL: cannot write fixture\n"); return 4; }
        f << "int answer(void) { return 42; }\n";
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
             pp_text.find("42") != std::string::npos &&
             pp_text.find("VALUE") == std::string::npos;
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
        if(count==1) GPU_CHECK(rt::copy(&job,jobs,sizeof(job),rt::device_to_host));
        SymRec sym{};
        if(env.num_syms>0 && env.num_syms<=8192)
            GPU_CHECK(rt::copy(&sym,syms+job.sym_id,sizeof(sym),rt::device_to_host));
        ok=count==1 && env.num_syms>0 && job.sym_id<env.num_syms &&
           sym.kind==SYM_FUNC && sym.is_defined && sym.section==SEC_TEXT;
        if(ok) std::printf("PASS: Stage 4.8a declaration jobs=%u syms=%u\\n",count,env.num_syms);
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
