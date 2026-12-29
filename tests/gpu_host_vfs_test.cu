#include "../src/host_vfs.hpp"
#include <vector>
int main() {
    namespace rt=gpu_runtime;
    GPU_CHECK(rt::set_device(0));
    constexpr size_t n=4099;
    // Exercise actual production persistent VFS slab and pinned staging buffer.
    PersistentVfsSlab slab;
    char* d=slab.ensure(n);
    char* h=nullptr;
    GPU_CHECK(rt::allocate_host(&h,n));
    for(size_t i=0;i<n;++i) h[i]=char(i%113);
    GPU_CHECK(rt::copy(d,h,n,rt::host_to_device));
    std::vector<char> result(n);
    GPU_CHECK(rt::copy(result.data(),d,n,rt::device_to_host));
    for(size_t i=0;i<n;++i) if(result[i]!=char(i%113)) return 1;
    GPU_CHECK(rt::release_host(h));
    // A subsequent ensure must reuse the same slab.
    char* d2=slab.ensure(n);
    if(d2==nullptr || d2==d) return 1;
    slab.release();
    if(slab.d_base!=nullptr || slab.cap!=0) return 1;
    std::printf("PASS: host VFS slab and pinned upload, %zu bytes\n",n);
    return 0;
}
