#include "../src/host_vfs.hpp"
#include "../src/gpu_preprocess.cuh"
#include "../src/gpu_lexer.cuh"
#include "../src/gpu_struct_index.cuh"
#include <cstdio>
#include <fstream>
#include <string>
#include <vector>

int main() {
    namespace rt = gpu_runtime;
    GPU_CHECK(rt::set_device(0));
    const std::string path = "/tmp/gpucc-gfx900-frontend-fixture.c";
    {
        std::ofstream f(path);
        if (!f) { std::fprintf(stderr, "FAIL: cannot write fixture\n"); return 4; }
        f << "#define VALUE 42\nint answer(void) { int x = VALUE; { x = x + 1; } return x; }\n";
    }
    HostVfsBuilder builder;
    GpuVfs vfs{};
    auto ids = builder.build_and_upload({path}, {}, "", {}, vfs, {}, true);
    if (ids.size() != 1) { std::fprintf(stderr, "FAIL: VFS ids\n"); HostVfsBuilder::free_gpu(vfs); return 4; }
    TuDesc tu{}; tu.tu_id = 0; tu.vfs_file_id = ids[0];
    TuDesc* dtu = nullptr;
    GPU_CHECK(rt::allocate(&dtu, sizeof(tu)));
    GPU_CHECK(rt::copy(dtu, &tu, sizeof(tu), rt::host_to_device));
    TokenStreamSoA ts{};
    double pp=0, dfa=0, tok=0, idx=0;
    run_gpu_preprocessor(vfs, dtu, 1, ts, pp, false, nullptr);
    GPU_CHECK(rt::copy(&tu, dtu, sizeof(tu), rt::device_to_host));
    bool ok = tu.error_code == 0 && tu.pp_len > 1 &&
              uint64_t(tu.pp_off) + tu.pp_len <= ts.src_size;
    std::vector<char> src;
    if (ok) {
        src.resize(ts.src_size);
        GPU_CHECK(rt::copy(src.data(), ts.d_src, src.size(), rt::device_to_host));
        std::string pp_text(src.data()+tu.pp_off, tu.pp_len);
        ok = pp_text.back() == '\0' &&
             pp_text.find("42") != std::string::npos &&
             pp_text.find("VALUE") == std::string::npos;
    }
    if (!ok) {
        std::fprintf(stderr, "FAIL: preprocess err=%d off=%u len=%u size=%u\n",
                     tu.error_code, tu.pp_off, tu.pp_len, ts.src_size);
    } else {
        run_gpu_data_parallel_lexer(ts, dtu, 1, dfa, tok);
        run_gpu_structural_indexer(ts, dtu, 1, idx);
        GPU_CHECK(rt::copy(&tu, dtu, sizeof(tu), rt::device_to_host));
        const uint32_t n = ts.total_tokens;
        ok = n > 0 && tu.error_code == 0 && tu.tok_start == 0 && tu.tok_count == n;
        if (ok) {
            std::vector<uint8_t> kinds(n);
            std::vector<uint32_t> offs(n), lens(n), matches(n);
            std::vector<int32_t> depths(n);
            std::vector<uint64_t> values(n);
            std::vector<uint16_t> flags(n);
            GPU_CHECK(rt::copy(kinds.data(), ts.d_kind, n, rt::device_to_host));
            GPU_CHECK(rt::copy(offs.data(), ts.d_off, n*sizeof(uint32_t), rt::device_to_host));
            GPU_CHECK(rt::copy(lens.data(), ts.d_len, n*sizeof(uint32_t), rt::device_to_host));
            GPU_CHECK(rt::copy(matches.data(), ts.d_match, n*sizeof(uint32_t), rt::device_to_host));
            GPU_CHECK(rt::copy(depths.data(), ts.d_depth, n*sizeof(int32_t), rt::device_to_host));
            GPU_CHECK(rt::copy(values.data(), ts.d_val, n*sizeof(uint64_t), rt::device_to_host));
            GPU_CHECK(rt::copy(flags.data(), ts.d_flags, n*sizeof(uint16_t), rt::device_to_host));
            const std::vector<std::pair<TokKind, std::string>> expected_tokens = {
                {TK_INT_KW,"int"}, {TK_IDENT,"answer"}, {TK_LPAREN,"("},
                {TK_VOID_KW,"void"}, {TK_RPAREN,")"}, {TK_LBRACE,"{"},
                {TK_INT_KW,"int"}, {TK_IDENT,"x"}, {TK_ASSIGN,"="},
                {TK_INT,"42"}, {TK_SEMI,";"}, {TK_LBRACE,"{"},
                {TK_IDENT,"x"}, {TK_ASSIGN,"="}, {TK_IDENT,"x"},
                {TK_PLUS,"+"}, {TK_INT,"1"}, {TK_SEMI,";"},
                {TK_RBRACE,"}"}, {TK_RETURN,"return"}, {TK_IDENT,"x"},
                {TK_SEMI,";"}, {TK_RBRACE,"}"}, {TK_EOF,""}
            };
            if (n != expected_tokens.size()) {
                std::fprintf(stderr,"FAIL: token count got=%u expected=%zu\n",n,expected_tokens.size());
                ok=false;
            }
            for (size_t i=0; i<n && i<expected_tokens.size(); ++i) {
                const bool in_tu = offs[i]>=tu.pp_off &&
                    uint64_t(offs[i])+lens[i]<=uint64_t(tu.pp_off)+tu.pp_len;
                const std::string spelling = in_tu && kinds[i]!=TK_EOF ?
                    std::string(src.data()+offs[i], lens[i]) : std::string();
                const bool value_ok = kinds[i]!=TK_INT ||
                    values[i]==(spelling=="42" ? 42u : 1u);
                if (!in_tu || kinds[i]!=(uint8_t)expected_tokens[i].first ||
                    spelling!=expected_tokens[i].second || flags[i]!=0 || !value_ok) {
                    std::fprintf(stderr,"FAIL: token %zu kind=%u spelling='%s' flags=%u value=%llu\n",
                        i,(unsigned)kinds[i],spelling.c_str(),(unsigned)flags[i],
                        (unsigned long long)values[i]);
                    ok=false;
                }
            }
            std::vector<uint32_t> expected(n, UINT32_MAX), stack;
            int32_t depth=0;
            unsigned braces=0, literals=0;
            for (uint32_t i=0; i<n; ++i) {
                if (uint64_t(offs[i])+lens[i]>ts.src_size || depths[i]!=depth) ok=false;
                if (kinds[i]==TK_LBRACE) { stack.push_back(i); ++depth; ++braces; }
                if (kinds[i]==TK_RBRACE) {
                    if (stack.empty()) ok=false;
                    else { auto j=stack.back(); stack.pop_back(); expected[i]=j; expected[j]=i; }
                    --depth; ++braces;
                }
                if (kinds[i]==TK_INT && lens[i]==2 &&
                    offs[i]+2<=src.size() && src[offs[i]]=='4' && src[offs[i]+1]=='2') ++literals;
            }
            for (uint32_t i=0;i<n;++i) if (matches[i]!=expected[i]) ok=false;
            if (!stack.empty() || depth!=0 || braces!=4 || literals!=1 ||
                kinds.back()!=TK_EOF || offs.back()!=tu.pp_off+tu.pp_len-1 ||
                lens.back()!=1) ok=false;
        }
        if (!ok) std::fprintf(stderr, "FAIL: integrated token/index output tokens=%u err=%d\n",n,tu.error_code);
        else std::printf("PASS: integrated frontend %u tokens pp=%.3f dfa=%.3f tok=%.3f idx=%.3f ms\n",n,pp,dfa,tok,idx);
    }
    if (ts.d_src) GPU_CHECK(rt::release(ts.d_src));
    if (ts.d_kind) GPU_CHECK(rt::release(ts.d_kind));
    if (ts.d_off) GPU_CHECK(rt::release(ts.d_off));
    if (ts.d_len) GPU_CHECK(rt::release(ts.d_len));
    if (ts.d_val) GPU_CHECK(rt::release(ts.d_val));
    if (ts.d_flags) GPU_CHECK(rt::release(ts.d_flags));
    if (ts.d_match) GPU_CHECK(rt::release(ts.d_match));
    if (ts.d_depth) GPU_CHECK(rt::release(ts.d_depth));
    if (ts.d_line) GPU_CHECK(rt::release(ts.d_line));
    GPU_CHECK(rt::release(dtu));
    HostVfsBuilder::free_gpu(vfs);
    idx_release_cache(); lex_release_cache(); pp_release_cache();
    return ok ? 0 : 4;
}
