#include "../src/gpu_arch_d_primitives.cuh"
#include "../src/gpu_arch_d_hip_compat.cuh"
#include "../src/gpu_x86_enc.cuh"
#include "../src/gpu_types.cuh"
#include "../src/gpu_ir.cuh"
#include <cstdio>
#include <cstdint>
#include <cstring>

int main() {
    FuncJob job = {};
    IrFuncMeta meta = {};
    meta.ir_off = 0;
    meta.ir_len = 2;
    IrOp ops[2] = {};
    ops[0].op = IR_MOV_RI32;
    ops[0].r1 = RAX;
    ops[0].imm = 42;
    ops[1].op = IR_RET;
    FuncJob* dj = nullptr;
    IrFuncMeta* dm = nullptr;
    IrOp* di = nullptr;
    uint32_t *dnext=nullptr, *dpos=nullptr, *dcb=nullptr, *drb=nullptr;
    uint8_t* dcode=nullptr;
    RelocRec* drel=nullptr;
#define ALLOC(p,n) GPU_CHECK(gpu_runtime::allocate(&(p),(n)))
    ALLOC(dj,sizeof(job)); ALLOC(dm,sizeof(meta)); ALLOC(di,sizeof(ops));
    ALLOC(dnext,sizeof(uint32_t)); ALLOC(dpos,sizeof(uint32_t)*2);
    ALLOC(dcb,sizeof(uint32_t)); ALLOC(drb,sizeof(uint32_t));
    ALLOC(dcode,256); ALLOC(drel,sizeof(RelocRec)*4);
#undef ALLOC
    GPU_CHECK(gpu_runtime::copy(dj,&job,sizeof(job),gpu_runtime::host_to_device));
    GPU_CHECK(gpu_runtime::copy(dm,&meta,sizeof(meta),gpu_runtime::host_to_device));
    GPU_CHECK(gpu_runtime::copy(di,ops,sizeof(ops),gpu_runtime::host_to_device));
    GPU_CHECK(gpu_runtime::clear(dnext,0,sizeof(uint32_t)));
    GPU_CHECK(gpu_runtime::clear(dcb,0,sizeof(uint32_t)));
    GPU_CHECK(gpu_runtime::clear(drb,0,sizeof(uint32_t)));
    GPU_CHECK(gpu_runtime::clear(dcode,0xCC,256));
    hipLaunchKernelGGL(k_arch_d_lower_x86,dim3(1),dim3(64),0,0,
        dj,nullptr,1,dnext,di,dm,dpos,dcode,dcb,256,drel,drb,4);
    GPU_CHECK(gpu_runtime::last_error());
    GPU_CHECK(gpu_runtime::synchronize());
    uint8_t code[256]={};
    uint32_t cb=0,rb=0;
    GPU_CHECK(gpu_runtime::copy(&job,dj,sizeof(job),gpu_runtime::device_to_host));
    GPU_CHECK(gpu_runtime::copy(code,dcode,sizeof(code),gpu_runtime::device_to_host));
    GPU_CHECK(gpu_runtime::copy(&cb,dcb,sizeof(cb),gpu_runtime::device_to_host));
    GPU_CHECK(gpu_runtime::copy(&rb,drb,sizeof(rb),gpu_runtime::device_to_host));
    const uint8_t expected[]={0xB8,0x2A,0,0,0,0xC3};
    bool ok = job.error_code==0 && job.code_len==sizeof(expected) &&
              job.reloc_count==0 && rb==0 && cb>=sizeof(expected) &&
              job.code_off+sizeof(expected)<=sizeof(code) &&
              std::memcmp(code+job.code_off,expected,sizeof(expected))==0;
    if(!ok) {
        std::printf("FAIL error=%d off=%u len=%u reloc=%u cb=%u rb=%u bytes:",
            job.error_code,job.code_off,job.code_len,job.reloc_count,cb,rb);
        for(unsigned i=0;i<16 && job.code_off+i<sizeof(code);++i)
            std::printf(" %02X",code[job.code_off+i]);
        std::puts("");
        return 1;
    }
    GPU_CHECK(gpu_runtime::release(dj)); GPU_CHECK(gpu_runtime::release(dm));
    GPU_CHECK(gpu_runtime::release(di)); GPU_CHECK(gpu_runtime::release(dnext));
    GPU_CHECK(gpu_runtime::release(dpos)); GPU_CHECK(gpu_runtime::release(dcb));
    GPU_CHECK(gpu_runtime::release(drb)); GPU_CHECK(gpu_runtime::release(dcode));
    GPU_CHECK(gpu_runtime::release(drel));
    std::puts("PASS: gfx900 production IR lowering emitted B8 2A 00 00 00 C3");
    return 0;
}
