#include "../src/host_vfs.hpp"
#include "../src/gpu_preprocess.cuh"
#include <fstream>
#include <string>
#include <vector>

static bool contains(const std::string& s,const char* x){ return s.find(x)!=std::string::npos; }
int main() {
    namespace rt=gpu_runtime;
    GPU_CHECK(rt::set_device(0));
    const char* path="/tmp/gpucc-gfx900-pp-fixture.c";
    {
        std::ofstream f(path);
        f << "#define BASE 40\n"
             "#define ADD2(x) ((x) + 2)\n"
             "#if BASE == 40\n"
             "int answer = ADD2(BASE);\n"
             "#else\n"
             "int answer = -1;\n"
             "#endif\n";
    }
    HostVfsBuilder builder;
    GpuVfs vfs{};
    auto fids=builder.build_and_upload({path}, {}, "", {}, vfs, {}, true);
    if(fids.size()!=1) return 2;
    TuDesc htu{}; htu.tu_id=0; htu.vfs_file_id=fids[0];
    TuDesc* dtu=nullptr;
    GPU_CHECK(rt::allocate(&dtu,sizeof(htu)));
    GPU_CHECK(rt::copy(dtu,&htu,sizeof(htu),rt::host_to_device));
    TokenStreamSoA ts{};
    double ms=0;
    run_gpu_preprocessor(vfs,dtu,1,ts,ms,false,nullptr);
    GPU_CHECK(rt::copy(&htu,dtu,sizeof(htu),rt::device_to_host));
    if(htu.error_code!=0 || htu.pp_len==0 || htu.pp_off+htu.pp_len>ts.src_size) {
        std::fprintf(stderr,"preprocessor metadata failure: err=%d off=%u len=%u total=%u\n",htu.error_code,htu.pp_off,htu.pp_len,ts.src_size);
        return 3;
    }
    std::vector<char> out(htu.pp_len+1,0);
    GPU_CHECK(rt::copy(out.data(),ts.d_src+htu.pp_off,htu.pp_len,rt::device_to_host));
    std::string text(out.data(),htu.pp_len);
    std::printf("PREPROCESSED BEGIN\n%.*s\nPREPROCESSED END\n",(int)text.size(),text.data());
    bool ok=contains(text,"int answer") && contains(text,"40") && contains(text,"2") &&
            !contains(text,"ADD2") && !contains(text,"BASE") && !contains(text,"-1") &&
            !contains(text,"#define") && !contains(text,"#if") && !contains(text,"#else") && !contains(text,"#endif");
    if(ts.d_src) GPU_CHECK(rt::release(ts.d_src));
    GPU_CHECK(rt::release(dtu));
    HostVfsBuilder::free_gpu(vfs);
    pp_release_cache();
    if(!ok) { std::fprintf(stderr,"unexpected preprocessor output\n"); return 4; }
    std::printf("PASS: real GPU preprocessor fixture, %u bytes, %.3f ms\n",htu.pp_len,ms);
    return 0;
}
