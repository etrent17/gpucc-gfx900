#include "../src/gpu_arch_d_primitives.cuh"
#include "../src/gpu_arch_d_hip_compat.cuh"
#include "../src/gpu_arch_d_compact.cuh"
#include <vector>
#include <algorithm>
#include <cstdio>
#include <cstring>
int main() {
    constexpr uint32_t T = 2, STRIDE = 64, NS = 80;
    const uint32_t counts[T] = {33, 5}, offsets[T] = {0, 33};
    constexpr uint32_t TOTAL = 38;
    std::vector<FuncJob> raw(T * STRIDE), flat(TOTAL);
    std::vector<SymRec> syms(T * NS);
    std::vector<TuEnv> env(T);
    std::vector<TuDesc> tus(T);
    for (uint32_t t = 0; t < T; ++t) {
        env[t].num_syms = NS;
        env[t].syms = nullptr;
        for (uint32_t i = 0; i < counts[t]; ++i) {
            auto& job = raw[t * STRIDE + i];
            job.sym_id = i;
            job.func_flags = (i % 3u == 0u) ? 1u : 0u;
            syms[t * NS + i].is_referenced = (i % 3u == 0u && i % 2u == 0u) ? 1u : 0u;
        }
    }
    FuncJob *d_raw=nullptr,*d_flat=nullptr;
    SymRec* d_syms=nullptr;
    TuEnv* d_env=nullptr;
    TuDesc* d_tus=nullptr;
    uint32_t *d_counts=nullptr,*d_offsets=nullptr,*d_map=nullptr,*d_alive=nullptr,*d_queue=nullptr,*d_tail=nullptr;
#define ALLOC(ptr,bytes) GPU_CHECK(gpu_runtime::allocate(&(ptr),bytes))
    ALLOC(d_raw,sizeof(FuncJob)*raw.size());
    ALLOC(d_flat,sizeof(FuncJob)*TOTAL);
    ALLOC(d_syms,sizeof(SymRec)*syms.size());
    ALLOC(d_env,sizeof(TuEnv)*T);
    ALLOC(d_tus,sizeof(TuDesc)*T);
    ALLOC(d_counts,sizeof(counts));
    ALLOC(d_offsets,sizeof(offsets));
    ALLOC(d_map,sizeof(uint32_t)*T*NS);
    ALLOC(d_alive,sizeof(uint32_t)*TOTAL);
    ALLOC(d_queue,sizeof(uint32_t)*TOTAL);
    ALLOC(d_tail,sizeof(uint32_t));
#undef ALLOC
    for(uint32_t t=0;t<T;++t) env[t].syms=d_syms+t*NS;
    GPU_CHECK(gpu_runtime::copy(d_raw,raw.data(),sizeof(FuncJob)*raw.size(),gpu_runtime::host_to_device));
    GPU_CHECK(gpu_runtime::copy(d_syms,syms.data(),sizeof(SymRec)*syms.size(),gpu_runtime::host_to_device));
    GPU_CHECK(gpu_runtime::copy(d_env,env.data(),sizeof(TuEnv)*T,gpu_runtime::host_to_device));
    GPU_CHECK(gpu_runtime::copy(d_tus,tus.data(),sizeof(TuDesc)*T,gpu_runtime::host_to_device));
    GPU_CHECK(gpu_runtime::copy(d_counts,counts,sizeof(counts),gpu_runtime::host_to_device));
    GPU_CHECK(gpu_runtime::copy(d_offsets,offsets,sizeof(offsets),gpu_runtime::host_to_device));
    GPU_CHECK(gpu_runtime::clear(d_tail,0,sizeof(uint32_t)));
    hipLaunchKernelGGL(k_compact_and_seed_d,dim3(T),dim3(256),0,0,
        d_raw,d_counts,d_offsets,T,STRIDE,NS,d_tus,d_env,d_flat,d_map,d_alive,d_queue,d_tail);
    GPU_CHECK(gpu_runtime::last_error());
    GPU_CHECK(gpu_runtime::synchronize());
    std::vector<uint32_t> map(T*NS),alive(TOTAL),queue(TOTAL);
    uint32_t tail=0;
    GPU_CHECK(gpu_runtime::copy(flat.data(),d_flat,sizeof(FuncJob)*TOTAL,gpu_runtime::device_to_host));
    GPU_CHECK(gpu_runtime::copy(map.data(),d_map,sizeof(uint32_t)*map.size(),gpu_runtime::device_to_host));
    GPU_CHECK(gpu_runtime::copy(alive.data(),d_alive,sizeof(uint32_t)*TOTAL,gpu_runtime::device_to_host));
    GPU_CHECK(gpu_runtime::copy(queue.data(),d_queue,sizeof(uint32_t)*TOTAL,gpu_runtime::device_to_host));
    GPU_CHECK(gpu_runtime::copy(&tail,d_tail,sizeof(tail),gpu_runtime::device_to_host));
    GPU_CHECK(gpu_runtime::copy(tus.data(),d_tus,sizeof(TuDesc)*T,gpu_runtime::device_to_host));
    std::vector<uint32_t> expected_roots;
    for(uint32_t t=0;t<T;++t) {
        if(tus[t].func_start!=offsets[t]) { std::puts("FAIL TU offset"); return 1; }
        for(uint32_t i=0;i<NS;++i) {
            uint32_t expected=i<counts[t]?offsets[t]+i:UINT32_MAX;
            if(map[t*NS+i]!=expected) { std::printf("FAIL map tu=%u i=%u\n",t,i); return 1; }
        }
        for(uint32_t i=0;i<counts[t];++i) {
            uint32_t idx=offsets[t]+i;
            if(std::memcmp(&flat[idx],&raw[t*STRIDE+i],sizeof(FuncJob))) { std::printf("FAIL compact %u\n",idx); return 1; }
            uint32_t live=(i%3u!=0u || i%2u==0u)?1u:0u;
            if(alive[idx]!=live) { std::printf("FAIL alive %u\n",idx); return 1; }
            if(live) expected_roots.push_back(idx);
        }
    }
    if(tail!=expected_roots.size()) { std::printf("FAIL tail=%u expected=%zu\n",tail,expected_roots.size()); return 1; }
    std::sort(queue.begin(),queue.begin()+tail);
    std::sort(expected_roots.begin(),expected_roots.end());
    if(!std::equal(expected_roots.begin(),expected_roots.end(),queue.begin())) { std::puts("FAIL BFS roots"); return 1; }
    GPU_CHECK(gpu_runtime::release(d_raw)); GPU_CHECK(gpu_runtime::release(d_flat));
    GPU_CHECK(gpu_runtime::release(d_syms)); GPU_CHECK(gpu_runtime::release(d_env));
    GPU_CHECK(gpu_runtime::release(d_tus)); GPU_CHECK(gpu_runtime::release(d_counts));
    GPU_CHECK(gpu_runtime::release(d_offsets)); GPU_CHECK(gpu_runtime::release(d_map));
    GPU_CHECK(gpu_runtime::release(d_alive)); GPU_CHECK(gpu_runtime::release(d_queue));
    GPU_CHECK(gpu_runtime::release(d_tail));
    std::puts("PASS: production Architecture D compaction, symbol mapping and BFS roots");
    return 0;
}
