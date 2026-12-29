#include "../src/gpu_scan.cuh"
#include "../src/lex_dfa.cuh"
#include <vector>
#include <algorithm>

template<class T,class Op> bool check(const std::vector<T>& input,T init,Op op,bool sum=false) {
    namespace rt=gpu_runtime;
    size_t n=input.size(), bytes=n*sizeof(T), scratch_bytes=0;
    T *a=nullptr,*b=nullptr; void* scratch=nullptr;
    GPU_CHECK(rt::allocate(&a,bytes)); GPU_CHECK(rt::allocate(&b,bytes));
    GPU_CHECK(rt::copy(a,input.data(),bytes,rt::host_to_device));
    if(sum) GPU_CHECK(gpu_scan::exclusive_sum(nullptr,scratch_bytes,a,b,n));
    else GPU_CHECK(gpu_scan::exclusive_scan(nullptr,scratch_bytes,a,b,op,init,n));
    GPU_CHECK(rt::allocate(&scratch,std::max<size_t>(scratch_bytes,1)));
    if(sum) GPU_CHECK(gpu_scan::exclusive_sum(scratch,scratch_bytes,a,b,n));
    else GPU_CHECK(gpu_scan::exclusive_scan(scratch,scratch_bytes,a,b,op,init,n));
    GPU_CHECK(rt::synchronize());
    std::vector<T> output(n);
    GPU_CHECK(rt::copy(output.data(),b,bytes,rt::device_to_host));
    GPU_CHECK(rt::release(a)); GPU_CHECK(rt::release(b)); GPU_CHECK(rt::release(scratch));
    T expected=init;
    for(size_t i=0;i<n;++i) {
        if(output[i]!=expected) { std::fprintf(stderr,"Mismatch at %zu of %zu\n",i,n); return false; }
        expected=op(expected,input[i]);
    }
    return true;
}
int main() {
    GPU_CHECK(gpu_runtime::set_device(0));
    const char pattern[]="a/* comment */b//line\n\"string\\\"x\" 'c' / *";
    DfaComposeOp op;
    if(op(dfa_char_trans('/'),dfa_char_trans('*'))==op(dfa_char_trans('*'),dfa_char_trans('/'))) return 1;
    for(size_t n: {size_t(1),size_t(31),size_t(32),size_t(33),size_t(63),size_t(64),size_t(65),size_t(257),size_t(65539)}) {
        std::vector<uint32_t> sums(n);
        std::vector<uint64_t> trans(n);
        for(size_t i=0;i<n;++i) { sums[i]=i%13; trans[i]=dfa_char_trans(pattern[i%(sizeof(pattern)-1)]); }
        if(!check(sums,uint32_t(0),gpu_scan::Sum<uint32_t>{},true) || !check(trans,DFA_IDENTITY,op)) return 1;
        std::printf("PASS: exclusive sum and ordered DFA scan, %zu entries\n",n);
    }
    return 0;
}
