#include "../src/host_vfs.hpp"
#include "../src/gpu_preprocess.cuh"
#include <cstdio>
#include <filesystem>
#include <fstream>
#include <string>
#include <vector>

struct FileSpec { const char* name; const char* text; };
struct IncludeCase {
    const char* name;
    const char* main_text;
    std::vector<FileSpec> headers;
    std::vector<const char*> required;
    std::vector<const char*> forbidden;
    const char* exactly_once;
};

static size_t count_text(const std::string& s, const char* needle) {
    size_t n=0, p=0, len=std::strlen(needle);
    while ((p=s.find(needle,p)) != std::string::npos) { ++n; p += len; }
    return n;
}

static bool run_case(const IncludeCase& tc, unsigned index) {
    namespace rt=gpu_runtime;
    const std::string dir="/tmp/gpucc-gfx900-pp-include-"+std::to_string(index);
    std::filesystem::remove_all(dir);
    std::filesystem::create_directories(dir);
    const std::string main_path=dir+"/main.c";
    { std::ofstream f(main_path); f << tc.main_text; }
    for (const auto& h: tc.headers) { std::ofstream f(dir+"/"+h.name); f << h.text; }

    HostVfsBuilder builder;
    GpuVfs vfs{};
    auto fids=builder.build_and_upload({main_path},{dir},"",{},vfs,{},true);
    if (fids.size()!=1) {
        std::fprintf(stderr,"FAIL: %s: VFS upload returned %zu file ids\n",tc.name,fids.size());
        HostVfsBuilder::free_gpu(vfs); pp_release_cache(); return false;
    }

    TuDesc htu{}; htu.tu_id=0; htu.vfs_file_id=fids[0];
    TuDesc* dtu=nullptr;
    GPU_CHECK(rt::allocate(&dtu,sizeof(htu)));
    GPU_CHECK(rt::copy(dtu,&htu,sizeof(htu),rt::host_to_device));
    TokenStreamSoA ts{}; double ms=0;
    run_gpu_preprocessor(vfs,dtu,1,ts,ms,false,nullptr);
    GPU_CHECK(rt::copy(&htu,dtu,sizeof(htu),rt::device_to_host));

    bool ok=true; std::string text;
    if (htu.error_code!=0 || htu.pp_len==0 || htu.pp_off+htu.pp_len>ts.src_size) {
        std::fprintf(stderr,"FAIL: %s: metadata err=%d off=%u len=%u total=%u\n",
                     tc.name,htu.error_code,htu.pp_off,htu.pp_len,ts.src_size);
        ok=false;
    } else {
        std::vector<char> out(htu.pp_len+1,0);
        GPU_CHECK(rt::copy(out.data(),ts.d_src+htu.pp_off,htu.pp_len,rt::device_to_host));
        text.assign(out.data(),htu.pp_len);
        for (auto x:tc.required) if (text.find(x)==std::string::npos) {
            std::fprintf(stderr,"FAIL: %s: missing expected text: %s\n",tc.name,x); ok=false;
        }
        for (auto x:tc.forbidden) if (text.find(x)!=std::string::npos) {
            std::fprintf(stderr,"FAIL: %s: found forbidden text: %s\n",tc.name,x); ok=false;
        }
        if (tc.exactly_once && count_text(text,tc.exactly_once)!=1) {
            std::fprintf(stderr,"FAIL: %s: expected exactly one '%s', found %zu\n",
                         tc.name,tc.exactly_once,count_text(text,tc.exactly_once)); ok=false;
        }
    }
    if (!ok && !text.empty())
        std::fprintf(stderr,"PREPROCESSED %s BEGIN\n%.*s\nPREPROCESSED %s END\n",
                     tc.name,(int)text.size(),text.data(),tc.name);
    if (ts.d_src) GPU_CHECK(rt::release(ts.d_src));
    GPU_CHECK(rt::release(dtu)); HostVfsBuilder::free_gpu(vfs); pp_release_cache();
    std::filesystem::remove_all(dir);
    if (ok) std::printf("PASS: %s, %u bytes, %.3f ms\n",tc.name,htu.pp_len,ms);
    return ok;
}

int main() {
    GPU_CHECK(gpu_runtime::set_device(0));
    const std::vector<IncludeCase> cases={
      {"local include",
       "#include \"local.h\"\nint local_result = LOCAL_VALUE;\n",
       {{"local.h","#define LOCAL_VALUE 31\n"}},
       {"int local_result","31"},{"LOCAL_VALUE","#include","#define"},nullptr},
      {"include guard",
       "#include \"guarded.h\"\n#include \"guarded.h\"\n",
       {{"guarded.h","#ifndef GPUCC_GUARDED_H\n#define GPUCC_GUARDED_H\nint guard_marker = 1;\n#endif\n"}},
       {"int guard_marker"},{"GPUCC_GUARDED_H","#ifndef","#define","#endif"},"int guard_marker"},
      {"pragma once",
       "#include \"once.h\"\n#include \"once.h\"\n",
       {{"once.h","#pragma once\nint pragma_once_marker = 1;\n"}},
       {"int pragma_once_marker"},{"#pragma","#include"},"int pragma_once_marker"},
      {"cross-file macro expansion",
       "#include \"defs.h\"\n#include \"use.h\"\n",
       {{"defs.h","#define CROSS_VALUE 37\n#define CROSS_ADD(x) ((x) + 5)\n"},
        {"use.h","int cross_result = CROSS_ADD(CROSS_VALUE);\n"}},
       {"int cross_result","37","5"},{"CROSS_VALUE","CROSS_ADD","#define","#include"},nullptr}
    };
    unsigned passed=0;
    for (unsigned i=0;i<cases.size();++i) {
        if (!run_case(cases[i],i)) {
            std::fprintf(stderr,"Stage 3.5e-B stopped after %u/%zu passing cases\n",passed,cases.size());
            return 4;
        }
        ++passed;
    }
    std::printf("PASS: Stage 3.5e-B include/VFS preprocessor fixtures (%u/%zu)\n",passed,cases.size());
    return 0;
}
