#include "../src/gpu_lexer.cuh"
#include "../src/gpu_struct_index.cuh"
#include <cstdio>
#include <cstring>
#include <vector>
#include <string>

int main(){
 namespace rt=gpu_runtime;
 GPU_CHECK(rt::set_device(0));
 const char source[]="int first(void) { int x = 1; { x = 2; } return x; }\nint second(void) { }\n";
 const uint32_t text_n=(uint32_t)std::strlen(source),n=text_n+1;
 TokenStreamSoA ts{};ts.src_size=n;ts.src_cap=n;
 GPU_CHECK(rt::allocate(&ts.d_src,n));
 GPU_CHECK(rt::copy(ts.d_src,source,n,rt::host_to_device));
 TuDesc tu{};tu.tu_id=0;tu.pp_off=0;tu.pp_len=n;
 TuDesc* dtu=nullptr;GPU_CHECK(rt::allocate(&dtu,sizeof(tu)));
 GPU_CHECK(rt::copy(dtu,&tu,sizeof(tu),rt::host_to_device));
 double dfa=0,tok=0,idx=0;
 run_gpu_data_parallel_lexer(ts,dtu,1,dfa,tok);
 run_gpu_structural_indexer(ts,dtu,1,idx);
 std::vector<uint8_t> kind(ts.total_tokens);
 std::vector<uint32_t> off(ts.total_tokens),len(ts.total_tokens),match(ts.total_tokens);
 std::vector<int32_t> depth(ts.total_tokens);
 GPU_CHECK(rt::copy(kind.data(),ts.d_kind,kind.size(),rt::device_to_host));
 GPU_CHECK(rt::copy(off.data(),ts.d_off,off.size()*sizeof(uint32_t),rt::device_to_host));
 GPU_CHECK(rt::copy(len.data(),ts.d_len,len.size()*sizeof(uint32_t),rt::device_to_host));
 GPU_CHECK(rt::copy(match.data(),ts.d_match,match.size()*sizeof(uint32_t),rt::device_to_host));
 GPU_CHECK(rt::copy(depth.data(),ts.d_depth,depth.size()*sizeof(int32_t),rt::device_to_host));
 GPU_CHECK(rt::copy(&tu,dtu,sizeof(tu),rt::device_to_host));
 bool ok=true;
 if(tu.tok_start!=0||tu.tok_count!=ts.total_tokens){
  std::fprintf(stderr,"FAIL TU range start=%u count=%u total=%u\n",tu.tok_start,tu.tok_count,ts.total_tokens);ok=false;
 }
 std::vector<uint32_t> expected_match(ts.total_tokens,UINT32_MAX),stack;
 std::vector<int32_t> expected_depth(ts.total_tokens);
 int32_t d=0;unsigned braces=0;
 for(uint32_t i=0;i<ts.total_tokens;++i){
  expected_depth[i]=d;
  if(kind[i]==TK_LBRACE){stack.push_back(i);++d;++braces;}
  else if(kind[i]==TK_RBRACE){
   if(stack.empty()){std::fprintf(stderr,"FAIL unexpected closing brace token %u\n",i);ok=false;}
   else {uint32_t j=stack.back();stack.pop_back();expected_match[i]=j;expected_match[j]=i;}
   --d;++braces;
  }
  if(off[i]+len[i]>n){std::fprintf(stderr,"FAIL token range i=%u\n",i);ok=false;}
 }
 if(!stack.empty()||d!=0){std::fprintf(stderr,"FAIL unbalanced CPU reference\n");ok=false;}
 for(uint32_t i=0;i<ts.total_tokens;++i){
  if(match[i]!=expected_match[i]||depth[i]!=expected_depth[i]){
   std::fprintf(stderr,"FAIL token %u kind=%u depth=%d expected=%d match=%u expected=%u\n",
    i,(unsigned)kind[i],depth[i],expected_depth[i],match[i],expected_match[i]);ok=false;
  }
 }
 if(ts.total_tokens==0||kind.back()!=TK_EOF){std::fprintf(stderr,"FAIL missing EOF\n");ok=false;}
 if(ts.d_src)GPU_CHECK(rt::release(ts.d_src));
 if(ts.d_kind)GPU_CHECK(rt::release(ts.d_kind));
 if(ts.d_off)GPU_CHECK(rt::release(ts.d_off));
 if(ts.d_len)GPU_CHECK(rt::release(ts.d_len));
 if(ts.d_val)GPU_CHECK(rt::release(ts.d_val));
 if(ts.d_flags)GPU_CHECK(rt::release(ts.d_flags));
 if(ts.d_match)GPU_CHECK(rt::release(ts.d_match));
 if(ts.d_depth)GPU_CHECK(rt::release(ts.d_depth));
 if(ts.d_line)GPU_CHECK(rt::release(ts.d_line));
 GPU_CHECK(rt::release(dtu));idx_release_cache();lex_release_cache();
 if(!ok)return 4;
 std::printf("PASS: production lexer + structural indexer, %u tokens, %u braces, %.3f ms\n",ts.total_tokens,braces,idx);
 return 0;
}
