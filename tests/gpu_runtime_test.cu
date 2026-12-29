#include "../src/gpu_runtime.cuh"
#include <vector>
#include <cstring>

__global__ void increment(int* p, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) p[i] += 1;
}

int main() {
    namespace rt = gpu_runtime;
    int count = 0;
    GPU_CHECK(rt::device_count(&count));
    if (count < 1) return 1;
    GPU_CHECK(rt::set_device(0));
    rt::DeviceProperties props{};
    GPU_CHECK(rt::properties(&props, 0));
    std::printf("Device: %s, compute units/SMs: %d\n", props.name, props.multiProcessorCount);
#ifdef GPUCC_USE_HIP
    std::printf("Architecture: %s\n", props.gcnArchName);
    if (std::strncmp(props.gcnArchName, "gfx900", 6) != 0 ||
        (props.gcnArchName[6] != '\0' && props.gcnArchName[6] != ':')) return 1;
#endif
    constexpr int n = 65539;
    std::vector<int> host(n);
    int* device = nullptr;
    GPU_CHECK(rt::allocate(&device, n * sizeof(int)));
    GPU_CHECK(rt::clear(device, 0, n * sizeof(int)));
    GPU_CHECK(rt::copy(host.data(), device, n * sizeof(int), rt::device_to_host));
    for (int x : host) if (x != 0) return 1;
    for (int i = 0; i < n; ++i) host[i] = i;
    GPU_CHECK(rt::copy(device, host.data(), n * sizeof(int), rt::host_to_device));
    increment<<<(n+255)/256,256>>>(device,n);
    GPU_CHECK(rt::last_error());
    GPU_CHECK(rt::synchronize());
    GPU_CHECK(rt::copy(host.data(), device, n * sizeof(int), rt::device_to_host));
    GPU_CHECK(rt::release(device));
    for (int i = 0; i < n; ++i) if (host[i] != i+1) {
        std::fprintf(stderr,"Mismatch at %d: %d\n",i,host[i]);
        return 1;
    }
    std::printf("PASS: runtime compatibility, %d values correct\n",n);
    return 0;
}
