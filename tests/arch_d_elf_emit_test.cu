#include "../src/gpu_arch_d_primitives.cuh"
#include "../src/gpu_arch_d_hip_compat.cuh"
#include "../src/gpu_x86_enc.cuh"
#include "../src/gpu_types.cuh"
#include "../src/gpu_ir.cuh"
#include "../src/gpu_elf.cuh"
#include <cstdio>
#include <cstdint>
#include <vector>
#include <cstring>

int main() {
    const char name[] = "answer";
    const uint8_t code[] = {0xB8,0x2A,0,0,0,0xC3};
    TuDesc td = {}; td.func_start = 0; td.func_count = 1;
    TuEnv env = {}; env.num_syms = env.max_syms = 1;
    SymRec sym = {}; sym.kind = SYM_FUNC; sym.linkage = LINK_GLOBAL;
    sym.section = SEC_TEXT; sym.is_defined = 1; sym.name_len = sizeof(name)-1;
    FuncJob job = {}; job.sym_id = 0; job.tu_id = 0; job.code_len = sizeof(code);
    TuDesc *dt=nullptr; TuEnv *de=nullptr; SymRec *ds=nullptr; FuncJob *dj=nullptr;
    ElfOutputDesc *dout=nullptr; uint32_t *dsize=nullptr,*doffs=nullptr,*dmap=nullptr;
    uint8_t *dcode=nullptr,*dbuf=nullptr; char *dsrc=nullptr;
#define ALLOC(p,n) GPU_CHECK(gpu_runtime::allocate(&(p),(n)))
    ALLOC(dt,sizeof(td)); ALLOC(de,sizeof(env)); ALLOC(ds,sizeof(sym));
    ALLOC(dj,sizeof(job)); ALLOC(dout,sizeof(ElfOutputDesc));
    ALLOC(dsize,sizeof(uint32_t)); ALLOC(doffs,sizeof(uint32_t));
    ALLOC(dmap,sizeof(uint32_t)); ALLOC(dcode,sizeof(code));
    ALLOC(dsrc,sizeof(name)); ALLOC(dbuf,4096);
#undef ALLOC
    env.syms=ds;
    GPU_CHECK(gpu_runtime::copy(dt,&td,sizeof(td),gpu_runtime::host_to_device));
    GPU_CHECK(gpu_runtime::copy(de,&env,sizeof(env),gpu_runtime::host_to_device));
    GPU_CHECK(gpu_runtime::copy(ds,&sym,sizeof(sym),gpu_runtime::host_to_device));
    GPU_CHECK(gpu_runtime::copy(dj,&job,sizeof(job),gpu_runtime::host_to_device));
    GPU_CHECK(gpu_runtime::copy(dcode,code,sizeof(code),gpu_runtime::host_to_device));
    GPU_CHECK(gpu_runtime::copy(dsrc,name,sizeof(name),gpu_runtime::host_to_device));
    GPU_CHECK(gpu_runtime::clear(dbuf,0,4096));
    uint32_t zero=0;
    GPU_CHECK(gpu_runtime::copy(doffs,&zero,sizeof(zero),gpu_runtime::host_to_device));
    hipLaunchKernelGGL(k_elf_layout_tus,dim3(1),dim3(256),0,0,
        dt,1,de,dj,1,dsrc,dout,dsize);
    GPU_CHECK(gpu_runtime::last_error()); GPU_CHECK(gpu_runtime::synchronize());
    uint32_t size=0; ElfOutputDesc desc={};
    GPU_CHECK(gpu_runtime::copy(&size,dsize,sizeof(size),gpu_runtime::device_to_host));
    GPU_CHECK(gpu_runtime::copy(&desc,dout,sizeof(desc),gpu_runtime::device_to_host));
    if(size<64 || size>4096 || size!=desc.out_size || desc.text_size<sizeof(code)) {
        std::printf("FAIL layout size=%u text=%u\n",size,desc.text_size); return 1;
    }
    hipLaunchKernelGGL(k_elf_emit_tus,dim3(1),dim3(256),0,0,
        dt,1,de,dj,dcode,nullptr,dsrc,dout,doffs,dbuf,dmap,1,0u);
    GPU_CHECK(gpu_runtime::last_error()); GPU_CHECK(gpu_runtime::synchronize());
    hipLaunchKernelGGL(k_elf_emit_funcs,dim3(1),dim3(128),0,0,
        de,dj,1,dcode,nullptr,dout,dbuf,dmap,1);
    GPU_CHECK(gpu_runtime::last_error()); GPU_CHECK(gpu_runtime::synchronize());
    std::vector<uint8_t> bytes(size);
    GPU_CHECK(gpu_runtime::copy(bytes.data(),dbuf,size,gpu_runtime::device_to_host));
    GPU_CHECK(gpu_runtime::copy(&desc,dout,sizeof(desc),gpu_runtime::device_to_host));
    if(bytes[0]!=0x7f || bytes[1]!='E' || bytes[2]!='L' || bytes[3]!='F' ||
       desc.text_off+sizeof(code)>size ||
       std::memcmp(bytes.data()+desc.text_off,code,sizeof(code))!=0) {
        std::puts("FAIL ELF magic or emitted text"); return 1;
    }
    std::FILE* fp=std::fopen("build/arch-d-answer-gfx900.o","wb");
    if(!fp) { std::perror("fopen"); return 1; }
    size_t written=std::fwrite(bytes.data(),1,size,fp);
    if(std::fclose(fp)!=0 || written!=size) { std::puts("FAIL writing ELF"); return 1; }
    GPU_CHECK(gpu_runtime::release(dt)); GPU_CHECK(gpu_runtime::release(de));
    GPU_CHECK(gpu_runtime::release(ds)); GPU_CHECK(gpu_runtime::release(dj));
    GPU_CHECK(gpu_runtime::release(dout)); GPU_CHECK(gpu_runtime::release(dsize));
    GPU_CHECK(gpu_runtime::release(doffs)); GPU_CHECK(gpu_runtime::release(dmap));
    GPU_CHECK(gpu_runtime::release(dcode)); GPU_CHECK(gpu_runtime::release(dsrc));
    GPU_CHECK(gpu_runtime::release(dbuf));
    std::printf("PASS: GPU ELF emitted %u bytes to build/arch-d-answer-gfx900.o\n",size);
    return 0;
}
