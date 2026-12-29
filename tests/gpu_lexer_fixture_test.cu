#include "../src/gpu_lexer.cuh"
#include <cstdio>
#include <cstring>
#include <string>
#include <vector>

struct Expected { TokKind kind; const char* text; uint64_t val; bool check_val; };

int main() {
    namespace rt=gpu_runtime;
    GPU_CHECK(rt::set_device(0));
    const char source[]="int answer = ((40) + 2);\n";
    const uint32_t text_n=(uint32_t)std::strlen(source);
    const uint32_t n=text_n+1; // production preprocessor buffer includes a NUL TU separator

    TokenStreamSoA ts{};
    ts.src_size=n;
    ts.src_cap=n;
    GPU_CHECK(rt::allocate(&ts.d_src,n));
    GPU_CHECK(rt::copy(ts.d_src,source,n,rt::host_to_device));

    TuDesc htu{}; htu.tu_id=0; htu.pp_off=0; htu.pp_len=n;
    TuDesc* dtu=nullptr;
    GPU_CHECK(rt::allocate(&dtu,sizeof(htu)));
    GPU_CHECK(rt::copy(dtu,&htu,sizeof(htu),rt::host_to_device));

    double dfa_ms=0,tok_ms=0;
    run_gpu_data_parallel_lexer(ts,dtu,1,dfa_ms,tok_ms);

    std::vector<uint8_t> kind(ts.total_tokens);
    std::vector<uint32_t> off(ts.total_tokens),len(ts.total_tokens);
    std::vector<uint64_t> val(ts.total_tokens);
    std::vector<uint16_t> flags(ts.total_tokens);
    GPU_CHECK(rt::copy(kind.data(),ts.d_kind,kind.size()*sizeof(kind[0]),rt::device_to_host));
    GPU_CHECK(rt::copy(off.data(),ts.d_off,off.size()*sizeof(off[0]),rt::device_to_host));
    GPU_CHECK(rt::copy(len.data(),ts.d_len,len.size()*sizeof(len[0]),rt::device_to_host));
    GPU_CHECK(rt::copy(val.data(),ts.d_val,val.size()*sizeof(val[0]),rt::device_to_host));
    GPU_CHECK(rt::copy(flags.data(),ts.d_flags,flags.size()*sizeof(flags[0]),rt::device_to_host));

    const std::vector<Expected> exp={
      {TK_INT_KW,"int",0,false},{TK_IDENT,"answer",0,false},{TK_ASSIGN,"=",0,false},
      {TK_LPAREN,"(",0,false},{TK_LPAREN,"(",0,false},{TK_INT,"40",40,true},
      {TK_RPAREN,")",0,false},{TK_PLUS,"+",0,false},{TK_INT,"2",2,true},
      {TK_RPAREN,")",0,false},{TK_SEMI,";",0,false},{TK_EOF,"",0,false}
    };
    bool ok=ts.total_tokens==exp.size();
    if(!ok) std::fprintf(stderr,"FAIL: token count got=%u expected=%zu\n",ts.total_tokens,exp.size());
    const size_t m=ts.total_tokens<exp.size()?ts.total_tokens:exp.size();
    for(size_t i=0;i<m;++i){
        std::string text;
        if(exp[i].kind==TK_EOF) {
            if(off[i]!=text_n || len[i]!=1) {
                std::fprintf(stderr,"FAIL: EOF range off=%u len=%u expected off=%u len=1\n",off[i],len[i],text_n);
                ok=false;
            }
        } else if(off[i]+len[i]<=text_n) {
            text.assign(source+off[i],len[i]);
        } else {
            std::fprintf(stderr,"FAIL: token %zu range off=%u len=%u src=%u\n",i,off[i],len[i],n);
            ok=false;
        }
        if(kind[i]!=(uint8_t)exp[i].kind||text!=exp[i].text||flags[i]!=0||(exp[i].check_val&&val[i]!=exp[i].val)){
            std::fprintf(stderr,"FAIL: token %zu kind=%u/%u text='%s'/'%s' off=%u len=%u val=%llu flags=%u\n",i,(unsigned)kind[i],(unsigned)exp[i].kind,text.c_str(),exp[i].text,off[i],len[i],(unsigned long long)val[i],(unsigned)flags[i]);ok=false;
        }
    }

    if(ts.d_src) GPU_CHECK(rt::release(ts.d_src));
    if(ts.d_kind) GPU_CHECK(rt::release(ts.d_kind));
    if(ts.d_off) GPU_CHECK(rt::release(ts.d_off));
    if(ts.d_len) GPU_CHECK(rt::release(ts.d_len));
    if(ts.d_val) GPU_CHECK(rt::release(ts.d_val));
    if(ts.d_flags) GPU_CHECK(rt::release(ts.d_flags));
    if(ts.d_match) GPU_CHECK(rt::release(ts.d_match));
    if(ts.d_depth) GPU_CHECK(rt::release(ts.d_depth));
    if(ts.d_line) GPU_CHECK(rt::release(ts.d_line));
    GPU_CHECK(rt::release(dtu));
    lex_release_cache();

    if(!ok) return 4;
    std::printf("PASS: production lexer token stream (%zu/%zu), dfa=%.3f ms tok=%.3f ms\n",exp.size(),exp.size(),dfa_ms,tok_ms);
    return 0;
}
