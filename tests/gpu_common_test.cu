#include "../src/common.cuh"
__global__ void common_probe(uint64_t* out) {
    const char word[]="gpucc";
    out[0]=fnv1a_hash(word,5);
    out[1]=dev_strlen(word);
    out[2]=dev_streq_cstr(word,5,"gpucc");
    out[3]=is_ident_start_ch('_') && is_ident_cont_ch('9') && !is_ident_start_ch('9');
    out[4]=dfa_apply(dfa_char_trans('/'),S_CODE);
    out[5]=TK_LBRACE != TK_RBRACE;
}
int main() {
    namespace rt=gpu_runtime;
    GPU_CHECK(rt::set_device(0));
    const auto& info=gpu_dev_info();
    if(info.sm_count<=0 || info.vram_bytes==0) return 1;
    rt::DeviceProperties props{};
    GPU_CHECK(rt::properties(&props,0));
    if(info.sm_count!=props.multiProcessorCount || info.vram_bytes!=props.totalGlobalMem) return 1;
    gpu_prefer_max_l1(common_probe);
    uint64_t* d=nullptr; uint64_t out[6]{};
    GPU_CHECK(rt::allocate(&d,sizeof(out)));
    common_probe<<<1,1>>>(d);
    GPU_CHECK(rt::last_error()); GPU_CHECK(rt::synchronize());
    GPU_CHECK(rt::copy(out,d,sizeof(out),rt::device_to_host));
    GPU_CHECK(rt::release(d));
    const uint64_t expected[]={fnv1a_hash("gpucc",5),5,1,1,S_SLASH,1};
    for(unsigned i=0;i<6;++i) if(out[i]!=expected[i]) {
        std::fprintf(stderr,"Mismatch at %u\n",i); return 1;
    }
    std::printf("PASS: common header, %d compute units/SMs, %zu bytes VRAM\n",info.sm_count,info.vram_bytes);
}
