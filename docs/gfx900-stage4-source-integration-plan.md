# Stage 4.8 — Production C frontend to Architecture D integration

Status: implementation in progress; **no end-to-end C-source execution accepted yet**.

## Baseline

Stage 3 `tests/gpu_frontend_fixture_test.cu` already exercises `HostVfsBuilder`, `run_gpu_preprocessor`, `run_gpu_data_parallel_lexer`, and `run_gpu_structural_indexer`. It verifies token values and structural matches but **does not construct `TuEnv` or `FuncJob`**.

Stage 4.6 uses handcrafted `IrOp` and Stage 4.7 uses handcrafted `IR_CALL_SYM`. Both verify production lowering and ELF output but not source parsing.

## Production entry points (verified in branch)

- `src/arch_d.cu`: `k_arch_d_decl_pass` (Phase 3A; calls `run_tu_decl_pass_dev_warp`).
- `src/arch_d.cu`: `k_arch_d_parse_to_ir<false,false>` and `k_arch_d_parse_to_ir<true,true>` (production function parsing).
- `src/gpu_parse_lean.cuh`: `k_arch_d_parse_lean` (optional optimized path; **not required for first acceptance**).
- `src/gpu_ir.cuh`: `k_arch_d_lower_x86`.
- `src/gpu_elf.cuh`: `k_elf_layout_tus`, `k_elf_emit_tus`, `k_elf_emit_funcs`.

The declaration pass needs allocated and initialized `TuEnv` arrays (symbols, types, fields, params, symbol/tag hashes, data/rodata), `FuncJob` storage, `DeclScratch`, deferred-declaration buffers and counters. Do not pass null placeholders for buffers the production kernel may dereference.

## Incremental acceptance gates

1. **4.8a declaration:** Starting from the Stage 3 VFS/preprocessor/lexer/indexer fixture, use source `int answer(void) { return 42; }`; allocate/initialize the declaration state using the same capacities and hash initialization as the production Architecture D host driver. Run `k_arch_d_decl_pass` and verify exactly one defined global function symbol and one function job with valid body token range. Preserve the original Stage 3 fixture.
2. **4.8b parsing:** Run the production parser on the declaration-created job. Inspect the emitted `IrFuncMeta`, IR length, job error flags, and IR op sequence. No handcrafted IR permitted.
3. **4.8c execution:** Feed that IR to production x86 lowering and ELF layout/emission; link a separate C harness and verify `answer()==42` on the CPU.
4. **4.8d breadth:** external call through C source, arithmetic, locals, multiple functions/TUs, negative tests.
5. **Regression:** rerun all Stage 2/3/4 fixtures and document actual gfx900 hardware results.

## Important constraints

- The existing `src/arch_d.cu` host driver is CUDA-oriented; do not treat the full driver as HIP-ready merely because its device kernels compile.
- Keep HIP-specific adapters isolated; preserve the original CUDA path.
- Do not replace the production declaration/parser stages with manually fabricated symbols or IR and call that end-to-end C support.
- Avoid promoting `GPUCC_ARCH_D_EXPERIMENTAL_DIVERGENCE` to default until divergent warp32 paths are validated.
- Only merge Stage 4 after user-approved hardware acceptance.
