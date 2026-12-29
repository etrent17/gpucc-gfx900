# gfx900 Stage 4.9a — Full Architecture D HIP host-driver audit

Status: historical source audit; Stage 4 production acceptance subsequently passed (see final record below).

## Goal
Port the existing production Architecture D orchestration to HIP rather than adding fixture-specific declaration/type workarounds. Preserve the CUDA implementation and original upstream attribution.

## Verified baseline
- `src/arch_d.cu` is already guarded by `GPUCC_USE_HIP` and includes `gpu_arch_d_hip_compat.cuh` and `gpu_arch_d_primitives.cuh`.
- Stage 4.2 `tests/arch-d-hip.mk` successfully produced a HIP-compiled **relocatable host object**, not a linked executable.
- Stage 4.8a–c passed on gfx900 with standalone fixtures; Stage 4.8d exposed unresolved function types (`UINT32_MAX`) when fixture orchestration skipped the production lazy deferred-function stage.
- The production driver performs declaration, compaction/reachability, then `k_arch_d_decl_deferred_funcs_lazy` on claimed live declarations before general parsing. Calling the parser directly on raw jobs is not equivalent.

## CUDA/HIP host surface in src/arch_d.cu
Source scan found 309 textual CUDA runtime call sites across 16 distinct names:
`cudaEventCreate`, `cudaEventCreateWithFlags`, `cudaEventDestroy`, `cudaEventElapsedTime`, `cudaEventRecord`, `cudaEventSynchronize`, `cudaFree`, `cudaFuncSetAttribute`, `cudaMalloc`, `cudaMemcpy`, `cudaMemcpyAsync`, `cudaMemset`, `cudaMemsetAsync`, `cudaOccupancyMaxActiveBlocksPerMultiprocessor`, `cudaStreamCreateWithFlags`, `cudaStreamSynchronize`, `cudaStreamWaitEvent`. The existing HIP compatibility header aliases these runtime interfaces; audit error handling, stream ordering and behavior under HIP instead of assuming aliases imply correctness.

CUB call sites use `DeviceRadixSort::SortPairsDescending`, `DeviceScan::ExclusiveSum`, and `DeviceReduce::Sum`. `src/gpu_arch_d_primitives.cuh` already wraps all three with rocPRIM, previously tested in isolation.

## Risks and required gates
1. **Link closure**: object compilation does not establish that the HIP host driver, frontend, VFS, code emission, and ELF merge link together. Determine the production executable build graph and HIP-compatible host dependencies first.
2. **Device semantics**: experimental warp32 divergence adapter has incomplete coverage. Retain the opt-in flag and run dedicated divergent-function tests.
3. **Execution ordering**: validate stream/event dependencies, asynchronous copies, scratch reuse, and kernel synchronization on gfx900.
4. **Reachability and deferred signatures**: exercise the real compaction/BFS/lazy deferred-function path. Require valid `TY_FUNC` types before function-call parsing.
5. **Output correctness**: validate actual C source through frontend, declaration, parser, lowering, ELF, host linker and CPU; inspect relocations with `readelf` and `objdump`.
6. **CUDA preservation**: HIP adaptations must be conditional; CUDA regression is unverified without a CUDA-capable test host.

## Next implementation milestone (4.9b)
Identify and add a HIP-linked executable target using the existing production compiler entry point and required translation units. Begin with a link-only gate, then a smoke test on gfx900. Do not claim full functionality until the linked driver compiles and executes real C programs.

## Acceptance
Production end-to-end C compilation and CPU execution for constants, arithmetic, locals, same-TU calls, external calls, and multiple translation units; Stage 2/3/4 regression gates; documented CUDA verification limits. Merge requires explicit user approval.

## Stage 4 — production Architecture D acceptance (2026-12-29)

**Result: passed on the reported WX 9100-class gfx900 hardware.** The default HIP build links the production frontend, Architecture D and CLI. The GPU pipeline produces x86-64 ELF objects for host linking and CPU execution.

- Clean default build and CLI help passed.
- Constant return, arithmetic, local initialization and same-TU calls returned 42 through the host harness after diagnostic synchronization was removed.
- External helper relocation and host linking, plus production two-TU compilation and linking, passed.
- Full-participation warp32 and masked divergence/reconvergence (64 launches) passed. The validated unsuffixed HIP implementation is enabled by default via GPUCC_ARCH_D_EXPERIMENTAL_DIVERGENCE; shuffles require participating source lanes and do not implement arbitrary CUDA mask synchronization.
- Stage 2/3 regression targets and selected Stage 4 primitives, IR, ELF, arithmetic, local and relocation targets passed, as reported by the hardware operator.
- Unsupported Architecture A was rejected with exit 127.
- The standalone call diagnostic is excluded from acceptance because it skips production deferred-function signature resolution; production calls passed.

Acceptance is focused, not full C99/GNU-C conformance, daemon validation, large-codebase support or performance certification. CUDA is not a supported production backend in this fork. Existing occupancy warnings and correctness-first -O0 production build remain; no AMD benchmark claims are made. Exact ROCm version and complete logs were not captured in this record.
