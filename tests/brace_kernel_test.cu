#include "../src/gpu_runtime.cuh"
#include "brace_kernel_generated.cuh"
#include <vector>
#include <cstdint>

template<class K> bool run() {
    namespace rt = gpu_runtime;
    // 300 pairs, including a pair crossing a block boundary.
    // Insert an unmatched brace before the pairs and after them.
    constexpr unsigned pairs = 300, n = 2*pairs+2;
    std::vector<K> keys(n);
    std::vector<uint32_t> vals(n), match(n), expected(n, UINT32_MAX);
    std::vector<uint8_t> kind(n);
    for (unsigned i=0;i<n;++i) vals[i]=n-1-i;
    keys[0]=0; kind[vals[0]]=TK_RBRACE;
    for (unsigned j=0;j<pairs;++j) {
        unsigned i=2*j+1;
        keys[i]=keys[i+1]=K(j+1);
        kind[vals[i]]=TK_LBRACE; kind[vals[i+1]]=TK_RBRACE;
        expected[vals[i]]=vals[i+1]; expected[vals[i+1]]=vals[i];
    }
    keys[n-1]=K(pairs+1); kind[vals[n-1]]=TK_LBRACE;
    K* dk=nullptr; uint32_t *dv=nullptr,*dm=nullptr; uint8_t* dt=nullptr;
    GPU_CHECK(rt::allocate(&dk,n*sizeof(K)));
    GPU_CHECK(rt::allocate(&dv,n*sizeof(uint32_t)));
    GPU_CHECK(rt::allocate(&dm,n*sizeof(uint32_t)));
    GPU_CHECK(rt::allocate(&dt,n*sizeof(uint8_t)));
    GPU_CHECK(rt::copy(dk,keys.data(),n*sizeof(K),rt::host_to_device));
    GPU_CHECK(rt::copy(dv,vals.data(),n*sizeof(uint32_t),rt::host_to_device));
    GPU_CHECK(rt::copy(dt,kind.data(),n*sizeof(uint8_t),rt::host_to_device));
    GPU_CHECK(rt::clear(dm,255,n*sizeof(uint32_t)));
    k_link_matched_braces<K><<<(n+255)/256,256>>>(dk,dv,n,dt,dm);
    GPU_CHECK(rt::last_error());
    GPU_CHECK(rt::synchronize());
    GPU_CHECK(rt::copy(match.data(),dm,n*sizeof(uint32_t),rt::device_to_host));
    GPU_CHECK(rt::release(dk)); GPU_CHECK(rt::release(dv));
    GPU_CHECK(rt::release(dm)); GPU_CHECK(rt::release(dt));
    for(unsigned i=0;i<n;++i) if(match[i]!=expected[i]) {
        std::fprintf(stderr,"Mismatch at %u: %u != %u\n",i,match[i],expected[i]);
        return false;
    }
    std::printf("PASS: k_link_matched_braces, %zu-bit keys, %u entries\n",sizeof(K)*8,n);
    return true;
}
int main() {
    GPU_CHECK(gpu_runtime::set_device(0));
    return run<uint32_t>() && run<uint64_t>() ? 0 : 1;
}
