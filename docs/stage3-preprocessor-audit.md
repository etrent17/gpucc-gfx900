# Stage 3.1 — Preprocessor dependency audit

Baseline: 74d79e6f0aab7e85c91e80344281cefaf8067821. Stage 2 HIP regression passed per hardware operator; CUDA dry run passed, actual CUDA build and execution remain unverified.

## Scope
Inspected src/gpu_preprocess.cuh (12,658 lines), src/common.cuh, src/gpu_runtime.cuh and src/host_vfs.hpp. Counts are textual references, including comments, not execution counts.

## Runtime
Preprocessor references: cudaMemcpy 47, cudaMemset 49, cudaEventRecord 29, cudaEventElapsedTime 22, cudaFree 15, cudaMalloc 14, cudaEventCreate 10, cudaEventDestroy 10, cudaFuncSetAttribute 4, cudaEventSynchronize 2, cudaDeviceSynchronize 1. Host VFS also uses cudaMallocHost and cudaFreeHost. Common header directly includes CUDA runtime and uses device queries and NVIDIA shared-memory carveout hints.

## Libraries
22 CUB DeviceScan references: 20 ExclusiveSum and 2 ExclusiveScan (custom DFA composition). Introduce a portable scan boundary; verify rocPRIM availability and custom noncommutative operation ordering, scratch sizing, and edge cases. Defer sort and block reductions until later frontend slices.

## Wavefront hazards
17 __syncwarp, 10 __shfl_sync, 6 __ballot_sync, 1 __all_sync, 54 __ldg, 21 __syncthreads references. Audit mask width, active lanes, barriers and memory ordering. k_pp_skeleton_fast and k_pp_skeleton use 32-thread blocks and 32-bit masks; investigate preserving logical 32-lane behavior before changing algorithms. k_pp_gather_chunks uses threadIdx.x & 31; audit logical subgroup indexing. Do not assume HIP intrinsic substitution is correct. Review atomics, clock64, constant memory, launch bounds and resource limits. NVIDIA carveout hints should remain CUDA-only.

## Next slices
1. Extend shared runtime API with events, pinned host allocation, device-to-device copy and device queries; test on gfx900.
2. Verify rocPRIM headers and build focused exclusive sum and ordered custom scan tests.
3. Validate logical 32-lane collectives and shared-memory synchronization on gfx900.
4. Port common header and host VFS runtime boundaries, then compile a focused preprocessor translation unit. Capture compiler errors; avoid broad mechanical changes.
5. Validate preprocessor outputs against fixtures, starting with simple source and progressing to includes, macros, conditionals and caches.

No production code changes in this audit. No claim that the full preprocessor compiles or executes under HIP yet.
