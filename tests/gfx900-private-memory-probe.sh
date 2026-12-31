#!/usr/bin/env bash
# Run from repository root. No production source changes.
set -uo pipefail
unset HSA_NO_SCRATCH_RECLAIM
out=$(mktemp -d /tmp/gpucc-private-memory.XXXXXX)
echo "Logs: $out"
git rev-parse HEAD | tee "$out/revision.log"
cat >"$out/probe.cpp" <<'EOF'
#include <hip/hip_runtime.h>
#include <cstdio>
#include <cstdlib>
#include <initializer_list>
#define CHECK(x) do { auto e=(x); if(e!=hipSuccess){fprintf(stderr,"%s: %s\n",#x,hipGetErrorString(e)); return 1;} }while(0)
__global__ void probe(unsigned *out) {
    volatile unsigned local[22242];
    unsigned id=blockIdx.x*blockDim.x+threadIdx.x;
    for(unsigned i=0;i<22242;i++) local[i]=i+id;
    unsigned sum=0;
    for(unsigned i=0;i<22242;i++) sum+=local[i];
    out[id]=sum;
}
int main(int argc,char**argv) {
    unsigned blocks=argc>1?atoi(argv[1]):1;
    if(blocks<1||blocks>2)return 2;
    CHECK(hipSetDevice(0));
    size_t n=0;
    auto e=hipDeviceGetLimit(&n,hipLimitStackSize);
    printf("Initial stack: %zu status=%s\n",n,hipGetErrorString(e));
    if(argc>2){
        size_t requested=strtoull(argv[2],nullptr,10);
        CHECK(hipDeviceSetLimit(hipLimitStackSize,requested));
        CHECK(hipDeviceGetLimit(&n,hipLimitStackSize));
        printf("Actual stack: %zu\n",n);
    }
    unsigned *d=nullptr, h[64]={};
    CHECK(hipMalloc(&d,blocks*32*sizeof(unsigned)));
    probe<<<blocks,32>>>(d);
    CHECK(hipGetLastError());
    CHECK(hipDeviceSynchronize());
    CHECK(hipMemcpy(h,d,blocks*32*sizeof(unsigned),hipMemcpyDeviceToHost));
    CHECK(hipFree(d));
    for(unsigned id=0;id<blocks*32;id++){
        unsigned expected=0;
        for(unsigned i=0;i<22242;i++)expected+=i+id;
        if(h[id]!=expected){fprintf(stderr,"Mismatch id=%u\n",id);return 3;}
    }
    puts("PASS");
    return 0;
}
EOF
run() {
    local name=$1; shift
    timeout 300 "$@" 2>&1 | tee "$out/$name.log"
    local rc=${PIPESTATUS[0]}
    printf '%s exit=%s\n' "$name" "$rc" | tee -a "$out/status.log"
    return "$rc"
}
run build "${HIPCC:-/opt/rocm/bin/hipcc}" --offload-arch=gfx900 -O0 "$out/probe.cpp" -o "$out/probe" || exit 1
run scratch-one "$out/probe" 1 || true
run scratch-two "$out/probe" 2 || true
run scratch-two-stack "$out/probe" 2 262144 || true
echo "Results: $out/status.log"
cat "$out/status.log"
