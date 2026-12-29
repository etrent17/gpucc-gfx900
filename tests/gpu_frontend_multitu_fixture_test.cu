#include "../src/host_vfs.hpp"
#include "../src/gpu_preprocess.cuh"
#include "../src/gpu_lexer.cuh"
#include "../src/gpu_struct_index.cuh"
#include <cstdio>
#include <filesystem>
#include <fstream>
#include <string>
#include <vector>

int main() {
 namespace rt=gpu_runtime;
 GPU_CHECK(rt::set_device(0));
 const std::string dir="/tmp/gpucc-gfx900-frontend-multitu";
 std::filesystem::create_directories(dir);
 const std::string a=dir+"/a.c",b=dir+"/b.c",h=dir+"/shared.h";
 {std::ofstream f(h);f<<"#ifndef GPUCC_SHARED_H\n#define GPUCC_SHARED_H\n#define SHARED 7\n#endif\n";}
 {std::ofstream f(a);f<<"#include \"shared.h\"\n#define LOCAL 101\nint first(void) { int x = SHARED + LOCAL; { x = x + 1; } return x; }\n";}
 {std::ofstream f(b);f<<"#include \"shared.h\"\n#define LOCAL 202\nint second(void) { int y = SHARED + LOCAL; { y = y + 2; } return y; }\n";}
 HostVfsBuilder builder;GpuVfs vfs{};
 auto ids=builder.build_and_upload({a,b},{dir},"",{},vfs,{},true);
 if(ids.size()!=2){std::fprintf(stderr,"FAIL: VFS returned %zu ids\n",ids.size());HostVfsBuilder::free_gpu(vfs);return 4;}
 TuDesc tus[2]{};
 for(unsigned i=0;i<2;++i){tus[i].tu_id=i;tus[i].vfs_file_id=ids[i];}
 TuDesc* dtu=nullptr;GPU_CHECK(rt::allocate(&dtu,sizeof(tus)));
 GPU_CHECK(rt::copy(dtu,tus,sizeof(tus),rt::host_to_device));
 TokenStreamSoA ts{};double pp=0,dfa=0,tok=0,idx=0;
 run_gpu_preprocessor(vfs,dtu,2,ts,pp,false,nullptr);
 GPU_CHECK(rt::copy(tus,dtu,sizeof(tus),rt::device_to_host));
 bool ok=true;
 std::vector<char> src(ts.src_size);
 if(ts.src_size)GPU_CHECK(rt::copy(src.data(),ts.d_src,ts.src_size,rt::device_to_host));
 for(unsigned t=0;t<2;++t){
  const auto& u=tus[t];
  if(u.error_code || u.pp_len<2 || uint64_t(u.pp_off)+u.pp_len>src.size()){ok=false;continue;}
  std::string text(src.data()+u.pp_off,u.pp_len-1);
  const char* own=t==0?"101":"202";
  const char* other=t==0?"202":"101";
  if(src[u.pp_off+u.pp_len-1]!=0 || text.find(own)==std::string::npos ||
     text.find(other)!=std::string::npos || text.find("SHARED")!=std::string::npos ||
     text.find("LOCAL")!=std::string::npos || text.find("7")==std::string::npos)ok=false;
 }
 if(ok){
  run_gpu_data_parallel_lexer(ts,dtu,2,dfa,tok);
  run_gpu_structural_indexer(ts,dtu,2,idx);
  GPU_CHECK(rt::copy(tus,dtu,sizeof(tus),rt::device_to_host));
  const uint32_t n=ts.total_tokens;
  std::vector<uint8_t> kind(n);
  std::vector<uint32_t> off(n),len(n),match(n);
  std::vector<int32_t> depth(n);
  if(n){
   GPU_CHECK(rt::copy(kind.data(),ts.d_kind,n,rt::device_to_host));
   GPU_CHECK(rt::copy(off.data(),ts.d_off,n*sizeof(uint32_t),rt::device_to_host));
   GPU_CHECK(rt::copy(len.data(),ts.d_len,n*sizeof(uint32_t),rt::device_to_host));
   GPU_CHECK(rt::copy(match.data(),ts.d_match,n*sizeof(uint32_t),rt::device_to_host));
   GPU_CHECK(rt::copy(depth.data(),ts.d_depth,n*sizeof(int32_t),rt::device_to_host));
  }
  uint32_t cursor=0;
  for(unsigned t=0;t<2;++t){
   const auto& u=tus[t];
   if(u.error_code || u.tok_start!=cursor || u.tok_count==0 ||
      uint64_t(cursor)+u.tok_count>n){ok=false;break;}
   const uint32_t end=cursor+u.tok_count;
   if(kind[end-1]!=TK_EOF || off[end-1]!=u.pp_off+u.pp_len-1 || len[end-1]!=1)ok=false;
   std::vector<uint32_t> stack;
   int32_t d=0;unsigned braces=0;
   for(uint32_t i=cursor;i<end;++i){
    if(off[i]<u.pp_off || uint64_t(off[i])+len[i]>uint64_t(u.pp_off)+u.pp_len || depth[i]!=d)ok=false;
    if(kind[i]==TK_LBRACE){stack.push_back(i);++d;++braces;}
    else if(kind[i]==TK_RBRACE){
     if(stack.empty())ok=false;
     else {auto j=stack.back();stack.pop_back();if(match[i]!=j||match[j]!=i)ok=false;}
     --d;++braces;
    } else if(match[i]!=UINT32_MAX)ok=false;
   }
   if(d!=0 || !stack.empty() || braces!=4)ok=false;
   cursor=end;
  }
  if(cursor!=n)ok=false;
  std::printf("%s: integrated two-TU frontend (%u tokens), pp=%.3f lex=%.3f+%.3f idx=%.3f ms\n",
              ok?"PASS":"FAIL",n,pp,dfa,tok,idx);
 }else std::fprintf(stderr,"FAIL: multi-TU preprocessing output\n");
 if(ts.d_src)GPU_CHECK(rt::release(ts.d_src));
 if(ts.d_kind)GPU_CHECK(rt::release(ts.d_kind));
 if(ts.d_off)GPU_CHECK(rt::release(ts.d_off));
 if(ts.d_len)GPU_CHECK(rt::release(ts.d_len));
 if(ts.d_val)GPU_CHECK(rt::release(ts.d_val));
 if(ts.d_flags)GPU_CHECK(rt::release(ts.d_flags));
 if(ts.d_match)GPU_CHECK(rt::release(ts.d_match));
 if(ts.d_depth)GPU_CHECK(rt::release(ts.d_depth));
 if(ts.d_line)GPU_CHECK(rt::release(ts.d_line));
 GPU_CHECK(rt::release(dtu));HostVfsBuilder::free_gpu(vfs);
 idx_release_cache();lex_release_cache();pp_release_cache();
 std::filesystem::remove_all(dir);
 return ok?0:4;
}
