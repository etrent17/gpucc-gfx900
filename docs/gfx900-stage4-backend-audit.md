# Stage 4.1 — Architecture D HIP dependency audit

Status: source-level audit only; **no HIP backend compile or execution has passed**. Baseline: master 0fe1a9fce3a54d4499d071478100fe7581a7f04a. Stage 4 branch: port/gfx900-stage4.

## Production dependency boundary

- `src/arch_d.cu` includes `compiler_api.hpp`, `gpu_x86_enc.cuh`, `gpu_types.cuh`, `gpu_decl_pass.cuh`, `gpu_func_codegen.cuh` (with `GPUCC_ARCH_D_ONLY`), `gpu_ir.cuh`, `gpu_parse_lean.cuh`, `gpu_elf.cuh`, `host_asm_emit.hpp`, `host_elf_merge.hpp`, and CUDA-specific `<cub/cub.cuh>`.
- `gpu_types.cuh` defines C types, symbol/section records, and SysV AMD64 layout; `gpu_x86_enc.cuh` supplies x86 machine-code encoding.
- `gpu_decl_pass.cuh` performs declaration/type processing and uses CUDA-style warp ballot/shuffle intrinsics.
- `gpu_func_codegen.cuh` supplies direct x86 codegen and an Architecture D conditional path.
- `gpu_ir.cuh` contains compact typed IR, optimization/register allocation, and parallel x86 lowering; its kernels use 32-lane shuffle operations.
- `gpu_parse_lean.cuh` supplies a warp-cooperative function parser; it uses 32-lane shuffle and `__launch_bounds__(64,16)`.
- `gpu_elf.cuh` handles GPU-side ELF production; `host_asm_emit.hpp`, `host_mini_x86_asm.hpp`, and `host_elf_merge.hpp` support host assembly/ELF processing.
- `compiler_api.hpp` exposes the Architecture D entry point and output buffers. `frontend.cu` retains CUDA allocations in PCH refresh; `main.cu` retains extensive CUDA device/memory management. Full HIP executable integration is a separate later gate.

## Known incompatibility categories to test

1. Direct CUDA runtime APIs and CUDA error types in `arch_d.cu` and orchestrators; existing `gpu_runtime.cuh` provides partial cross-platform wrappers.
2. CUB includes/algorithms versus rocPRIM/HIP equivalents. Inventory precise CUB calls before replacement.
3. CUDA warp32 intrinsics, masks and synchronization semantics. gfx900 has 64-lane hardware wavefronts; CUDA-style 32-lane logical groups need explicit correctness checks, not just compilation.
4. Launch bounds, shared-memory assumptions, kernel launch syntax, and GPU/host function qualifiers.
5. Host-side ELF output, symbol and relocation correctness, and x86-64 SysV ABI behavior must be validated separately from HIP compilation.

## First diagnostic gate

Run `make -f tests/arch-d-hip.mk arch-d-hip-compile GPU_ARCH=gfx900` on the actual ROCm host. This uses `hipcc` at `-O0` with `-fsyntax-only` on the **unmodified production** `src/arch_d.cu`, and intentionally stops at compiler diagnostics. Capture the first complete error output; do not infer success or automatically rewrite backend algorithms. CUDA build targets remain unchanged.

## Later acceptance gates

Compile a dedicated HIP backend object; execute a controlled frontend-produced TU through Architecture D; inspect emitted x86-64 ELF via readelf/objdump; link and execute CPU-verified C programs; rerun Stage 3 regressions and repeated Stage 4 hardware tests. No such gate is claimed here.
