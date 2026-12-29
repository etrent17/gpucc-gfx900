#include "../src/gpu_block.cuh"
#include <cstdint>
#include <cstdio>
#include <vector>
static constexpr unsigned THREADS=256;
template<class T>
__global__ void block_kernel(const T* input,T* prefixes,T* totals){
 using R=gpu_block::Reduce<T,THREADS>;
 using S=gpu_block::Scan<T,THREADS>;
 __shared__ typename R::TempStorage red;
 __shared__ typename S::TempStorage scan;
 unsigned i=blockIdx.x*THREADS+threadIdx.x;
 T x=input[i],total=R(red).sum(x);
 __syncthreads();
 T prefix{};
 S(scan).exclusive_sum(x,prefix);
 prefixes[i]=prefix;
 if(threadIdx.x==0)totals[blockIdx.x]=total;
}
template<class T>
bool check(const char* name){
 namespace rt=gpu_runtime;
 constexpr unsigned blocks=3,n=blocks*THREADS;
 std::vector<T> input(n);
 for(unsigned i=0;i<n;++i)input[i]=T((i*7)%13);
 T *di=nullptr,*dp=nullptr,*dt=nullptr;
 GPU_CHECK(rt::allocate(&di,n*sizeof(T)));
 GPU_CHECK(rt::allocate(&dp,n*sizeof(T)));
 GPU_CHECK(rt::allocate(&dt,blocks*sizeof(T)));
 GPU_CHECK(rt::copy(di,input.data(),n*sizeof(T),rt::host_to_device));
 block_kernel<T><<<blocks,THREADS>>>(di,dp,dt);
 GPU_CHECK(rt::last_error());GPU_CHECK(rt::synchronize());
 std::vector<T> prefixes(n),totals(blocks);
 GPU_CHECK(rt::copy(prefixes.data(),dp,n*sizeof(T),rt::device_to_host));
 GPU_CHECK(rt::copy(totals.data(),dt,blocks*sizeof(T),rt::device_to_host));
 bool ok=true;
 for(unsigned b=0;b<blocks;++b){
   T acc=0;
   for(unsigned t=0;t<THREADS;++t){
     unsigned i=b*THREADS+t;
     if(prefixes[i]!=acc){
       std::fprintf(stderr,"FAIL %s block=%u lane=%u prefix=%llu expected=%llu\n",name,b,t,(unsigned long long)prefixes[i],(unsigned long long)acc);
       ok=false;break;
     }
     acc=T(acc+input[i]);
   }
   if(totals[b]!=acc){
     std::fprintf(stderr,"FAIL %s block=%u total=%llu expected=%llu\n",name,b,(unsigned long long)totals[b],(unsigned long long)acc);
     ok=false;
   }
 }
 GPU_CHECK(rt::release(di));GPU_CHECK(rt::release(dp));GPU_CHECK(rt::release(dt));
 if(ok)std::printf("PASS: %s block reduce/scan (3 x 256)\n",name);
 return ok;
}
int main(){
 GPU_CHECK(gpu_runtime::set_device(0));
 if(!check<int32_t>("int32"))return 1;
 if(!check<uint32_t>("uint32"))return 1;
 std::puts("PASS: gpu_block primitives");return 0;
}
