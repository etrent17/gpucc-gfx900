#include "../src/gpu_sort.cuh"
#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <vector>

template<class K>
bool run_case(unsigned n, unsigned bits) {
    namespace rt=gpu_runtime;
    std::vector<K> keys(n);
    std::vector<uint32_t> vals(n);
    const uint64_t mask=(bits==sizeof(K)*8)?~uint64_t(0):((uint64_t(1)<<bits)-1);
    for(unsigned i=0;i<n;++i) {
        keys[i]=K(((uint64_t(i)*37+11)^(uint64_t(i/3)*13))&mask);
        vals[i]=i;
    }
    std::vector<unsigned> order(n);
    for(unsigned i=0;i<n;++i)order[i]=i;
    std::stable_sort(order.begin(),order.end(),[&](unsigned a,unsigned b){return keys[a]<keys[b];});
    K *ki=nullptr,*ko=nullptr; uint32_t *vi=nullptr,*vo=nullptr; void* scratch=nullptr;
    GPU_CHECK(rt::allocate(&ki,n*sizeof(K)));GPU_CHECK(rt::allocate(&ko,n*sizeof(K)));
    GPU_CHECK(rt::allocate(&vi,n*sizeof(uint32_t)));GPU_CHECK(rt::allocate(&vo,n*sizeof(uint32_t)));
    GPU_CHECK(rt::copy(ki,keys.data(),n*sizeof(K),rt::host_to_device));
    GPU_CHECK(rt::copy(vi,vals.data(),n*sizeof(uint32_t),rt::host_to_device));
    size_t bytes=0;
    GPU_CHECK(gpu_sort::sort_pairs(nullptr,bytes,ki,ko,vi,vo,n,0,bits));
    GPU_CHECK(rt::allocate(&scratch,bytes?bytes:1));
    GPU_CHECK(gpu_sort::sort_pairs(scratch,bytes,ki,ko,vi,vo,n,0,bits));
    GPU_CHECK(rt::synchronize());
    std::vector<K> got(n);std::vector<uint32_t> gotvals(n);
    GPU_CHECK(rt::copy(got.data(),ko,n*sizeof(K),rt::device_to_host));
    GPU_CHECK(rt::copy(gotvals.data(),vo,n*sizeof(uint32_t),rt::device_to_host));
    bool ok=true;
    for(unsigned i=0;i<n;++i)if(got[i]!=keys[order[i]]||gotvals[i]!=order[i]){
        std::fprintf(stderr,"FAIL pairs n=%u bits=%u i=%u got key=%llu val=%u expected key=%llu val=%u\n",n,bits,i,
          (unsigned long long)got[i],gotvals[i],(unsigned long long)keys[order[i]],order[i]);ok=false;break;
    }
    size_t key_bytes=0;
    GPU_CHECK(gpu_sort::sort_keys(nullptr,key_bytes,ki,ko,n,0,bits));
    void* key_scratch=nullptr;GPU_CHECK(rt::allocate(&key_scratch,key_bytes?key_bytes:1));
    GPU_CHECK(gpu_sort::sort_keys(key_scratch,key_bytes,ki,ko,n,0,bits));
    GPU_CHECK(rt::synchronize());GPU_CHECK(rt::copy(got.data(),ko,n*sizeof(K),rt::device_to_host));
    for(unsigned i=0;i<n;++i)if(got[i]!=keys[order[i]]){std::fprintf(stderr,"FAIL keys n=%u bits=%u i=%u\n",n,bits,i);ok=false;break;}
    GPU_CHECK(rt::release(key_scratch));GPU_CHECK(rt::release(scratch));
    GPU_CHECK(rt::release(ki));GPU_CHECK(rt::release(ko));GPU_CHECK(rt::release(vi));GPU_CHECK(rt::release(vo));
    if(ok)std::printf("PASS: radix sort %u-bit keys n=%u sorted_bits=%u\n",(unsigned)(sizeof(K)*8),n,bits);
    return ok;
}
int main(){
 GPU_CHECK(gpu_runtime::set_device(0));
 for(unsigned n: {1u,2u,31u,32u,33u,63u,64u,65u,257u,4097u}){
    if(!run_case<uint32_t>(n,32))return 1;
    if(!run_case<uint32_t>(n,20))return 1;
    if(!run_case<uint64_t>(n,64))return 1;
 }
 std::puts("PASS: gpu_sort radix key/pair tests");return 0;
}
