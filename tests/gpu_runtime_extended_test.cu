#include "../src/gpu_runtime.cuh"
#include <cmath>
#include <cstdint>

__global__ void bump(uint32_t* p, unsigned n) {
    unsigned i=blockIdx.x*blockDim.x+threadIdx.x;
    if(i<n) p[i]+=7;
}
int main() {
    namespace rt=gpu_runtime;
    GPU_CHECK(rt::set_device(0));
    int dev=-1;
    GPU_CHECK(rt::current_device(&dev));
    if(dev!=0) return 1;
    constexpr unsigned n=65539;
    constexpr size_t bytes=n*sizeof(uint32_t);
    uint32_t *host=nullptr,*a=nullptr,*b=nullptr;
    GPU_CHECK(rt::allocate_host(&host,bytes));
    GPU_CHECK(rt::allocate(&a,bytes));
    GPU_CHECK(rt::allocate(&b,bytes));
    for(unsigned i=0;i<n;++i) host[i]=i;
    GPU_CHECK(rt::copy(a,host,bytes,rt::host_to_device));
    GPU_CHECK(rt::copy(b,a,bytes,rt::device_to_device));
    GPU_CHECK(rt::prefer_shared(bump,50));
    rt::Event start{},stop{};
    GPU_CHECK(rt::event_create(&start));
    GPU_CHECK(rt::event_create(&stop));
    GPU_CHECK(rt::event_record(start));
    bump<<<(n+255)/256,256>>>(b,n);
    GPU_CHECK(rt::last_error());
    GPU_CHECK(rt::event_record(stop));
    GPU_CHECK(rt::event_synchronize(stop));
    float ms=-1;
    GPU_CHECK(rt::event_elapsed(&ms,start,stop));
    GPU_CHECK(rt::copy(host,b,bytes,rt::device_to_host));
    bool ok=std::isfinite(ms)&&ms>=0;
    for(unsigned i=0;i<n;++i) if(host[i]!=i+7) {
        std::fprintf(stderr,"Mismatch at %u: %u\n",i,host[i]); ok=false; break;
    }
    GPU_CHECK(rt::event_destroy(start));
    GPU_CHECK(rt::event_destroy(stop));
    GPU_CHECK(rt::release(a)); GPU_CHECK(rt::release(b));
    GPU_CHECK(rt::release_host(host));
    if(!ok) return 1;
    std::printf("PASS: extended runtime, %u values correct, event %.3f ms\n",n,ms);
    return 0;
}
