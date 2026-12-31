#include <hip/hip_runtime.h>
#include <cstdint>
#include <cstdio>

__device__ uint32_t g_probe_scalar = 0;
__device__ uint32_t g_probe_array[4] = {};

__global__ void write_probe_symbols() {
    if (threadIdx.x == 0) {
        g_probe_scalar = 0x51A7C0DEu;
        g_probe_array[0] = 0x10u;
        g_probe_array[1] = 0x20u;
        g_probe_array[2] = 0x30u;
        g_probe_array[3] = 0x40u;
    }
}

int main() {
    hipError_t err = hipSetDevice(0);
    if (err != hipSuccess) {
        std::fprintf(stderr, "hipSetDevice failed: %s\n", hipGetErrorString(err));
        return 1;
    }

    write_probe_symbols<<<1, 32>>>();
    err = hipGetLastError();
    if (err != hipSuccess) {
        std::fprintf(stderr, "kernel launch failed: %s\n", hipGetErrorString(err));
        return 1;
    }
    err = hipDeviceSynchronize();
    if (err != hipSuccess) {
        std::fprintf(stderr, "kernel sync failed: %s\n", hipGetErrorString(err));
        return 1;
    }

    uint32_t scalar = 0;
    uint32_t array[4] = {};
    // Keep each device symbol at the API call site. Passing g_probe_scalar
    // through a const void* wrapper parameter is not accepted by HIP-Clang.
    err = hipMemcpyFromSymbol(&scalar, g_probe_scalar, sizeof(scalar), 0,
                              hipMemcpyDeviceToHost);
    if (err != hipSuccess) {
        std::fprintf(stderr, "scalar symbol copy failed: %s\n", hipGetErrorString(err));
        return 1;
    }
    err = hipMemcpyFromSymbol(array, g_probe_array, sizeof(array), 0,
                              hipMemcpyDeviceToHost);
    if (err != hipSuccess) {
        std::fprintf(stderr, "array symbol copy failed: %s\n", hipGetErrorString(err));
        return 1;
    }

    const bool ok = scalar == 0x51A7C0DEu &&
                    array[0] == 0x10u && array[1] == 0x20u &&
                    array[2] == 0x30u && array[3] == 0x40u;
    std::printf("scalar=%08x array=%08x,%08x,%08x,%08x\n",
                scalar, array[0], array[1], array[2], array[3]);
    std::puts(ok ? "PASS: direct device-symbol copies" : "FAIL: copied values mismatch");
    return ok ? 0 : 1;
}
