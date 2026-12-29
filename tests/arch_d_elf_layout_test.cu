#include "../src/gpu_arch_d_primitives.cuh"
#include "../src/gpu_arch_d_hip_compat.cuh"
#include "../src/gpu_x86_enc.cuh"
#include "../src/gpu_types.cuh"
#include "../src/gpu_ir.cuh"
#include "../src/gpu_elf.cuh"
#include <cstdio>
#include <cstdint>

int main() {
    TuDesc td = {};
    td.func_start = 0;
    td.func_count = 1;
    TuEnv env = {};
    env.num_syms = 1;
    env.max_syms = 1;
    SymRec sym = {};
    sym.kind = SYM_FUNC;
    sym.section = SEC_TEXT;
    sym.is_defined = 1;
    FuncJob job = {};
    job.sym_id = 0;
    job.code_len = 6;
    job.reloc_count = 0;
    TuDesc* dt = nullptr;
    TuEnv* de = nullptr;
    SymRec* ds = nullptr;
    FuncJob* dj = nullptr;
    ElfOutputDesc* dout = nullptr;
    uint32_t* dsize = nullptr;
#define ALLOC(p,n) GPU_CHECK(gpu_runtime::allocate(&(p),(n)))
    ALLOC(dt,sizeof(td)); ALLOC(de,sizeof(env)); ALLOC(ds,sizeof(sym));
    ALLOC(dj,sizeof(job)); ALLOC(dout,sizeof(ElfOutputDesc)); ALLOC(dsize,sizeof(uint32_t));
#undef ALLOC
    env.syms = ds;
    GPU_CHECK(gpu_runtime::copy(dt,&td,sizeof(td),gpu_runtime::host_to_device));
    GPU_CHECK(gpu_runtime::copy(de,&env,sizeof(env),gpu_runtime::host_to_device));
    GPU_CHECK(gpu_runtime::copy(ds,&sym,sizeof(sym),gpu_runtime::host_to_device));
    GPU_CHECK(gpu_runtime::copy(dj,&job,sizeof(job),gpu_runtime::host_to_device));
    hipLaunchKernelGGL(k_elf_layout_tus,dim3(1),dim3(256),0,0,
        dt,1,de,dj,1,nullptr,dout,dsize);
    GPU_CHECK(gpu_runtime::last_error());
    GPU_CHECK(gpu_runtime::synchronize());
    ElfOutputDesc out = {};
    uint32_t size = 0;
    GPU_CHECK(gpu_runtime::copy(&out,dout,sizeof(out),gpu_runtime::device_to_host));
    GPU_CHECK(gpu_runtime::copy(&size,dsize,sizeof(size),gpu_runtime::device_to_host));
    GPU_CHECK(gpu_runtime::copy(&job,dj,sizeof(job),gpu_runtime::device_to_host));
    GPU_CHECK(gpu_runtime::copy(&sym,ds,sizeof(sym),gpu_runtime::device_to_host));
    if (!size || out.out_size != size || out.text_size < 6 ||
        out.text_reloc_count != 0 || out.data_reloc_count != 0 ||
        job.text_sec_off != 0 || sym.val != 0 || !sym.is_defined) {
        std::printf("FAIL size=%u out=%u text=%u reloc=%u job_off=%u sym_val=%lld\n",
            size,out.out_size,out.text_size,out.text_reloc_count,job.text_sec_off,(long long)sym.val);
        return 1;
    }
    GPU_CHECK(gpu_runtime::release(dt)); GPU_CHECK(gpu_runtime::release(de));
    GPU_CHECK(gpu_runtime::release(ds)); GPU_CHECK(gpu_runtime::release(dj));
    GPU_CHECK(gpu_runtime::release(dout)); GPU_CHECK(gpu_runtime::release(dsize));
    std::printf("PASS: production gfx900 ELF layout (text=%u object=%u bytes)\n",out.text_size,size);
    return 0;
}
