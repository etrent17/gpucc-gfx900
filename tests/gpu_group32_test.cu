#include "../src/gpu_group32.cuh"
#include <vector>
struct Result { uint32_t mask, all_true, all_false, broadcast, reverse, shared; };
__global__ void probe(Result* out) {
    namespace g=gpu_group32;
    __shared__ unsigned values[128];
    unsigned t=threadIdx.x, lane=g::lane(), group=t/32;
    unsigned base=blockIdx.x*1000+group*100;
    values[t]=base+lane;
    g::block_barrier();
    Result r{};
    r.mask=g::ballot((lane%4)==(group%4));
    r.all_true=g::all(lane<32);
    r.all_false=g::all(lane!=17);
    r.broadcast=g::shuffle(base+lane,7);
    r.reverse=g::shuffle(base+lane,31-lane);
    r.shared=values[group*32+((lane+1)&31)];
    out[blockIdx.x*blockDim.x+t]=r;
}
int main() {
    namespace rt=gpu_runtime;
    GPU_CHECK(rt::set_device(0));
    for(unsigned threads: {32u,64u,128u}) {
        constexpr unsigned blocks=7;
        unsigned n=threads*blocks;
        Result* d=nullptr;
        std::vector<Result> out(n);
        GPU_CHECK(rt::allocate(&d,n*sizeof(Result)));
        probe<<<blocks,threads>>>(d);
        GPU_CHECK(rt::last_error()); GPU_CHECK(rt::synchronize());
        GPU_CHECK(rt::copy(out.data(),d,n*sizeof(Result),rt::device_to_host));
        GPU_CHECK(rt::release(d));
        for(unsigned i=0;i<n;++i) {
            unsigned t=i%threads, lane=t%32, group=t/32, base=(i/threads)*1000+group*100;
            auto r=out[i];
            if(r.mask!=(0x11111111u<<(group%4)) || r.all_true!=1 || r.all_false!=0 ||
               r.broadcast!=base+7 || r.reverse!=base+31-lane || r.shared!=base+((lane+1)&31)) {
                std::fprintf(stderr,"FAIL: block size %u, index %u, mask %08x\n",threads,i,r.mask); return 1;
            }
        }
        std::printf("PASS: logical 32-lane collectives, %u threads/block, %u entries\n",threads,n);
    }
}
