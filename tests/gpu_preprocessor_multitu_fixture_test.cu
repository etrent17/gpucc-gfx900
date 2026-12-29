#include "../src/host_vfs.hpp"
#include "../src/gpu_preprocess.cuh"
#include <cstdio>
#include <filesystem>
#include <fstream>
#include <string>
#include <vector>

static bool check_tu(const char* name,const TuDesc& tu,const TokenStreamSoA& ts,const char* required,const char* forbidden){
 namespace rt=gpu_runtime;
 if(tu.error_code!=0||tu.pp_len==0||tu.pp_off+tu.pp_len>ts.src_size){std::fprintf(stderr,"FAIL: %s metadata err=%d off=%u len=%u total=%u\n",name,tu.error_code,tu.pp_off,tu.pp_len,ts.src_size);return false;}
 std::vector<char> out(tu.pp_len+1,0);GPU_CHECK(rt::copy(out.data(),ts.d_src+tu.pp_off,tu.pp_len,rt::device_to_host));std::string text(out.data(),tu.pp_len);
 bool ok=text.find(required)!=std::string::npos&&text.find(forbidden)==std::string::npos;
 if(!ok)std::fprintf(stderr,"FAIL: %s expected '%s', forbidden '%s'\nPREPROCESSED BEGIN\n%.*s\nPREPROCESSED END\n",name,required,forbidden,(int)text.size(),text.data());
 return ok;
}
int main(){
 namespace rt=gpu_runtime;GPU_CHECK(rt::set_device(0));
 const std::string dir="/tmp/gpucc-gfx900-pp-multitu";std::filesystem::remove_all(dir);std::filesystem::create_directories(dir);
 const std::string a=dir+"/a.c",b=dir+"/b.c";
 {std::ofstream f(a);f<<"#define TU_VALUE 101\nint tu_a_result = TU_VALUE;\n";}
 {std::ofstream f(b);f<<"#define TU_VALUE 202\nint tu_b_result = TU_VALUE;\n";}
 HostVfsBuilder builder;GpuVfs vfs{};auto fids=builder.build_and_upload({a,b},{},"",{},vfs,{},true);
 if(fids.size()!=2){std::fprintf(stderr,"FAIL: expected 2 TU file ids, got %zu\n",fids.size());HostVfsBuilder::free_gpu(vfs);return 2;}
 TuDesc htu[2]{};for(unsigned i=0;i<2;++i){htu[i].tu_id=i;htu[i].vfs_file_id=fids[i];}
 TuDesc* dtu=nullptr;GPU_CHECK(rt::allocate(&dtu,sizeof(htu)));GPU_CHECK(rt::copy(dtu,htu,sizeof(htu),rt::host_to_device));
 TokenStreamSoA ts{};double ms=0;run_gpu_preprocessor(vfs,dtu,2,ts,ms,false,nullptr);GPU_CHECK(rt::copy(htu,dtu,sizeof(htu),rt::device_to_host));
 bool ok=check_tu("translation unit A",htu[0],ts,"tu_a_result","202")&&check_tu("translation unit B",htu[1],ts,"tu_b_result","101");
 if(ts.d_src)GPU_CHECK(rt::release(ts.d_src));GPU_CHECK(rt::release(dtu));HostVfsBuilder::free_gpu(vfs);pp_release_cache();std::filesystem::remove_all(dir);
 if(!ok)return 4;std::printf("PASS: Stage 3.5e-D multiple translation units (2/2), %.3f ms\n",ms);return 0;
}
