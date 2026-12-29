#include "../src/host_vfs.hpp"
#include "../src/gpu_preprocess.cuh"
#include <cstdio>
#include <fstream>
#include <string>
#include <vector>

struct FixtureCase { const char* name; const char* source; std::vector<const char*> required; std::vector<const char*> forbidden; };
static bool contains(const std::string& s,const char* x){return s.find(x)!=std::string::npos;}

static bool run_fixture(const FixtureCase& tc,unsigned index){
 namespace rt=gpu_runtime;
 const std::string path="/tmp/gpucc-gfx900-pp-lexical-"+std::to_string(index)+".c";
 {std::ofstream f(path); if(!f){std::fprintf(stderr,"FAIL: %s: create fixture\n",tc.name);return false;} f<<tc.source;}
 HostVfsBuilder builder; GpuVfs vfs{};
 auto fids=builder.build_and_upload({path},{},"",{},vfs,{},true);
 if(fids.size()!=1){std::fprintf(stderr,"FAIL: %s: VFS upload\n",tc.name);HostVfsBuilder::free_gpu(vfs);pp_release_cache();return false;}
 TuDesc htu{}; htu.tu_id=0; htu.vfs_file_id=fids[0]; TuDesc* dtu=nullptr;
 GPU_CHECK(rt::allocate(&dtu,sizeof(htu))); GPU_CHECK(rt::copy(dtu,&htu,sizeof(htu),rt::host_to_device));
 TokenStreamSoA ts{}; double ms=0; run_gpu_preprocessor(vfs,dtu,1,ts,ms,false,nullptr);
 GPU_CHECK(rt::copy(&htu,dtu,sizeof(htu),rt::device_to_host));
 bool ok=true; std::string text;
 if(htu.error_code!=0||htu.pp_len==0||htu.pp_off+htu.pp_len>ts.src_size){std::fprintf(stderr,"FAIL: %s: metadata err=%d off=%u len=%u total=%u\n",tc.name,htu.error_code,htu.pp_off,htu.pp_len,ts.src_size);ok=false;}
 else {std::vector<char> out(htu.pp_len+1,0);GPU_CHECK(rt::copy(out.data(),ts.d_src+htu.pp_off,htu.pp_len,rt::device_to_host));text.assign(out.data(),htu.pp_len);
  for(auto x:tc.required)if(!contains(text,x)){std::fprintf(stderr,"FAIL: %s: missing: %s\n",tc.name,x);ok=false;}
  for(auto x:tc.forbidden)if(contains(text,x)){std::fprintf(stderr,"FAIL: %s: forbidden: %s\n",tc.name,x);ok=false;}
 }
 if(!ok&&!text.empty())std::fprintf(stderr,"PREPROCESSED %s BEGIN\n%.*s\nPREPROCESSED %s END\n",tc.name,(int)text.size(),text.data(),tc.name);
 if(ts.d_src)GPU_CHECK(rt::release(ts.d_src));GPU_CHECK(rt::release(dtu));HostVfsBuilder::free_gpu(vfs);pp_release_cache();
 if(ok)std::printf("PASS: %s, %u bytes, %.3f ms\n",tc.name,htu.pp_len,ms);return ok;
}
int main(){
 GPU_CHECK(gpu_runtime::set_device(0));
 const std::vector<FixtureCase> cases={
  {"stringification","#define STR_I(x) #x\n#define STR(x) STR_I(x)\nconst char *stringify_result = STR(alpha_beta);\n",{"stringify_result","\"alpha_beta\""},{"STR(","STR_I","#define"}},
  {"token pasting","#define CAT_I(a,b) a##b\n#define CAT(a,b) CAT_I(a,b)\nint CAT(paste_,result) = 17;\n",{"int paste_result","17"},{"CAT(","CAT_I","##","#define"}},
  {"directive-looking comments","/* #define COMMENT_FAKE 99 */\n// #if COMMENT_FAKE\nint comment_result = 23;\n// #endif\n",{"int comment_result","23"},{"COMMENT_FAKE 99"}},
  {"directive-looking strings","const char *string_result = \"#define STRING_FAKE 88 #if STRING_FAKE #endif\";\nint after_string = 1;\n",{"string_result","STRING_FAKE","int after_string"},{"88 88"}},
  {"escaped characters","const char *escape_result = \"quote=\\\" slash=\\\\ newline=\\n #define ESC_FAKE 1\";\nint escape_tail = 9;\n",{"escape_result","ESC_FAKE","int escape_tail","9"},{"#define ESC_FAKE 1\nint"}}
 };
 unsigned passed=0;for(unsigned i=0;i<cases.size();++i){if(!run_fixture(cases[i],i)){std::fprintf(stderr,"Stage 3.5e-C stopped after %u/%zu passing cases\n",passed,cases.size());return 4;}++passed;}
 std::printf("PASS: Stage 3.5e-C lexical preprocessor fixtures (%u/%zu)\n",passed,cases.size());return 0;
}
