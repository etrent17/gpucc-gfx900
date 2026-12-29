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
    const char names[] = "answer\0external_value";
    const uint8_t expected[] = {0xE8,0,0,0,0,0xC3};
    IrOp ops[2] = {};
    ops[0].op = IR_CALL_SYM; ops[0].imm = 1;
    ops[1].op = IR_RET;
    IrFuncMeta meta = {}; meta.ir_off = 0; meta.ir_len = 2;
    TuDesc td = {}; td.func_start = 0; td.func_count = 1;
    TuEnv env = {}; env.num_syms = env.max_syms = 2;
    SymRec syms[2] = {};
    syms[0].kind = SYM_FUNC; syms[0].linkage = LINK_GLOBAL;
    syms[0].section = SEC_TEXT; syms[0].is_defined = 1; syms[0].name_len = 6;
    syms[1].kind = SYM_FUNC; syms[1].linkage = LINK_EXTERN;
    syms[1].section = SEC_UNDEF; syms[1].name_off = 7; syms[1].name_len = 14;
    FuncJob job = {}; job.sym_id = 0; job.tu_id = 0; job.code_len = 0;
    TuDesc *dt=nullptr; TuEnv *de=nullptr; SymRec *ds=nullptr; FuncJob *dj=nullptr;
    ElfOutputDesc *dout=nullptr; uint32_t *dsize=nullptr,*doffs=nullptr,*dmap=nullptr;
    uint8_t *dcode=nullptr,*dbuf=nullptr; char *dsrc=nullptr;
    IrOp *di=nullptr; IrFuncMeta *dm=nullptr;
    uint32_t *dnext=nullptr,*dpos=nullptr,*dcb=nullptr,*drb=nullptr;
    RelocRec *drel=nullptr;
#define ALLOC(p,n) GPU_CHECK(gpu_runtime::allocate(&(p),(n)))
    ALLOC(dt,sizeof(td)); ALLOC(de,sizeof(env)); ALLOC(ds,sizeof(syms));
    ALLOC(dj,sizeof(job)); ALLOC(dout,sizeof(ElfOutputDesc));
    ALLOC(dsize,sizeof(uint32_t)); ALLOC(doffs,sizeof(uint32_t));
    ALLOC(dmap,sizeof(uint32_t)*2); ALLOC(dcode,256);
    ALLOC(di,sizeof(ops)); ALLOC(dm,sizeof(meta));
    ALLOC(dnext,sizeof(uint32_t)); ALLOC(dpos,sizeof(uint32_t)*2);
    ALLOC(dcb,sizeof(uint32_t)); ALLOC(drb,sizeof(uint32_t));
    ALLOC(drel,sizeof(RelocRec)*4);
    ALLOC(dsrc,sizeof(names)); ALLOC(dbuf,4096);
#undef ALLOC
    env.syms=ds;
    GPU_CHECK(gpu_runtime::copy(dt,&td,sizeof(td),gpu_runtime::host_to_device));
    GPU_CHECK(gpu_runtime::copy(de,&env,sizeof(env),gpu_runtime::host_to_device));
    GPU_CHECK(gpu_runtime::copy(ds,syms,sizeof(syms),gpu_runtime::host_to_device));
    GPU_CHECK(gpu_runtime::copy(dj,&job,sizeof(job),gpu_runtime::host_to_device));
    GPU_CHECK(gpu_runtime::copy(di,ops,sizeof(ops),gpu_runtime::host_to_device));
    GPU_CHECK(gpu_runtime::copy(dm,&meta,sizeof(meta),gpu_runtime::host_to_device));
    GPU_CHECK(gpu_runtime::clear(dnext,0,sizeof(uint32_t)));
    GPU_CHECK(gpu_runtime::clear(dcb,0,sizeof(uint32_t)));
    GPU_CHECK(gpu_runtime::clear(drb,0,sizeof(uint32_t)));
    GPU_CHECK(gpu_runtime::clear(dcode,0xCC,256));
    hipLaunchKernelGGL(k_arch_d_lower_x86,dim3(1),dim3(64),0,0,
        dj,nullptr,1,dnext,di,dm,dpos,dcode,dcb,256,drel,drb,4);
    GPU_CHECK(gpu_runtime::last_error()); GPU_CHECK(gpu_runtime::synchronize());
    uint32_t cb=0,rb=0;
    GPU_CHECK(gpu_runtime::copy(&job,dj,sizeof(job),gpu_runtime::device_to_host));
    GPU_CHECK(gpu_runtime::copy(&cb,dcb,sizeof(cb),gpu_runtime::device_to_host));
    GPU_CHECK(gpu_runtime::copy(&rb,drb,sizeof(rb),gpu_runtime::device_to_host));
    if(job.error_code || job.code_len!=sizeof(expected) || job.reloc_count!=1 || rb!=1 ||
       job.code_off+job.code_len>256 || cb<job.code_len) {
        std::printf("FAIL IR lowering error=%d len=%u off=%u cb=%u rb=%u\\n",
            job.error_code,job.code_len,job.code_off,cb,rb);
        return 1;
    }
    RelocRec rr = {};
    GPU_CHECK(gpu_runtime::copy(&rr,drel,sizeof(rr),gpu_runtime::device_to_host));
    if (rr.offset!=1 || rr.target_id!=1 || rr.addend!=-4 ||
        rr.type!=R_X86_64_PLT32 || rr.target_kind!=REL_SYM) {
        std::printf("FAIL relocation off=%u target=%u addend=%d type=%u kind=%u\n",
            rr.offset,rr.target_id,rr.addend,rr.type,rr.target_kind);
        return 1;
    }
    GPU_CHECK(gpu_runtime::copy(dsrc,names,sizeof(names),gpu_runtime::host_to_device));
    GPU_CHECK(gpu_runtime::clear(dbuf,0,4096));
    uint32_t zero=0;
    GPU_CHECK(gpu_runtime::copy(doffs,&zero,sizeof(zero),gpu_runtime::host_to_device));
    hipLaunchKernelGGL(k_elf_layout_tus,dim3(1),dim3(256),0,0,
        dt,1,de,dj,1,dsrc,dout,dsize);
    GPU_CHECK(gpu_runtime::last_error()); GPU_CHECK(gpu_runtime::synchronize());
    uint32_t size=0; ElfOutputDesc desc={};
    GPU_CHECK(gpu_runtime::copy(&size,dsize,sizeof(size),gpu_runtime::device_to_host));
    GPU_CHECK(gpu_runtime::copy(&desc,dout,sizeof(desc),gpu_runtime::device_to_host));
    if(size<64 || size>4096 || size!=desc.out_size || desc.text_size<sizeof(expected)) {
        std::printf("FAIL layout size=%u text=%u\n",size,desc.text_size); return 1;
    }
    hipLaunchKernelGGL(k_elf_emit_tus,dim3(1),dim3(256),0,0,
        dt,1,de,dj,dcode,drel,dsrc,dout,doffs,dbuf,dmap,1,0u);
    GPU_CHECK(gpu_runtime::last_error()); GPU_CHECK(gpu_runtime::synchronize());
    hipLaunchKernelGGL(k_elf_emit_funcs,dim3(1),dim3(128),0,0,
        de,dj,1,dcode,drel,dout,dbuf,dmap,1);
    GPU_CHECK(gpu_runtime::last_error()); GPU_CHECK(gpu_runtime::synchronize());
    std::vector<uint8_t> bytes(size);
    GPU_CHECK(gpu_runtime::copy(bytes.data(),dbuf,size,gpu_runtime::device_to_host));
    GPU_CHECK(gpu_runtime::copy(&desc,dout,sizeof(desc),gpu_runtime::device_to_host));
    if(bytes[0]!=0x7f || bytes[1]!='E' || bytes[2]!='L' || bytes[3]!='F' ||
       desc.text_off+sizeof(expected)>size ||
       std::memcmp(bytes.data()+desc.text_off,expected,sizeof(expected))!=0) {
        std::puts("FAIL ELF magic or emitted text"); return 1;
    }
    std::FILE* fp=std::fopen("build/arch-d-reloc-gfx900.o","wb");
    if(!fp) { std::perror("fopen"); return 1; }
    size_t written=std::fwrite(bytes.data(),1,size,fp);
    if(std::fclose(fp)!=0 || written!=size) { std::puts("FAIL writing ELF"); return 1; }
    GPU_CHECK(gpu_runtime::release(dt)); GPU_CHECK(gpu_runtime::release(de));
    GPU_CHECK(gpu_runtime::release(ds)); GPU_CHECK(gpu_runtime::release(dj));
    GPU_CHECK(gpu_runtime::release(dout)); GPU_CHECK(gpu_runtime::release(dsize));
    GPU_CHECK(gpu_runtime::release(doffs)); GPU_CHECK(gpu_runtime::release(dmap));
    GPU_CHECK(gpu_runtime::release(dcode)); GPU_CHECK(gpu_runtime::release(dsrc));
    GPU_CHECK(gpu_runtime::release(dbuf));
    GPU_CHECK(gpu_runtime::release(di)); GPU_CHECK(gpu_runtime::release(dm));
    GPU_CHECK(gpu_runtime::release(dnext)); GPU_CHECK(gpu_runtime::release(dpos));
    GPU_CHECK(gpu_runtime::release(dcb)); GPU_CHECK(gpu_runtime::release(drb));
    GPU_CHECK(gpu_runtime::release(drel));
    std::printf("PASS: relocation-bearing GPU IR lowering and ELF emission produced %u bytes to build/arch-d-answer-gfx900.o\n",size);
    return 0;
}
