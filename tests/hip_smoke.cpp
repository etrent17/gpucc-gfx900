#include <hip/hip_runtime.h>
#include <cstdio>
#include <vector>

#define HIP_CHECK(call) do { \
  hipError_t e = (call); \
  if (e != hipSuccess) { \
    std::fprintf(stderr, "%s:%d: %s\n", __FILE__, __LINE__, hipGetErrorString(e)); \
    return 1; \
  } \
} while (0)

__global__ void add(const int* a, const int* b, int* c, int n) {
  int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i < n) c[i] = a[i] + b[i];
}

int main() {
  int count = 0;
  HIP_CHECK(hipGetDeviceCount(&count));
  if (count < 1) {
    std::fprintf(stderr, "No HIP devices visible\n");
    return 1;
  }
  HIP_CHECK(hipSetDevice(0));

  constexpr int n = 1 << 20;
  std::vector<int> a(n, 17), b(n, 25), c(n);
  int *da = nullptr, *db = nullptr, *dc = nullptr;

  HIP_CHECK(hipMalloc(&da, n * sizeof(int)));
  HIP_CHECK(hipMalloc(&db, n * sizeof(int)));
  HIP_CHECK(hipMalloc(&dc, n * sizeof(int)));
  HIP_CHECK(hipMemcpy(da, a.data(), n * sizeof(int), hipMemcpyHostToDevice));
  HIP_CHECK(hipMemcpy(db, b.data(), n * sizeof(int), hipMemcpyHostToDevice));

  add<<<(n + 255) / 256, 256>>>(da, db, dc, n);
  HIP_CHECK(hipGetLastError());
  HIP_CHECK(hipDeviceSynchronize());
  HIP_CHECK(hipMemcpy(c.data(), dc, n * sizeof(int), hipMemcpyDeviceToHost));

  for (int i = 0; i < n; ++i) {
    if (c[i] != 42) {
      std::fprintf(stderr, "Mismatch at %d: got %d\n", i, c[i]);
      return 1;
    }
  }

  std::printf("PASS: %d values correct\n", n);
  hipFree(da);
  hipFree(db);
  hipFree(dc);
  return 0;
}
