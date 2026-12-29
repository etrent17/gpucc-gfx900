# Stage 4.4 — First production GPU x86-64 lowering acceptance

Hardware: MI25 with WX 9100 VBIOS (gfx900), user-reported validation.

- `tests/arch_d_ir_lower_test.cu` executed production `k_arch_d_lower_x86` using the experimental divergence adapter.
- IR input: `IR_MOV_RI32 RAX, 42`; `IR_RET`.
- Expected and verified x86-64 bytes: `B8 2A 00 00 00 C3` (`mov eax, 42; ret`).
- Fixture also verifies reported code length, zero relocations, and success status.
- Result: **PASS**, reported by hardware operator.

This is actual GPU-produced x86-64 machine code, **not yet** a GPU-produced ELF object, linked executable, or end-to-end C compilation. The existing HIP 37 MB host object is a separate build artifact.

## Next gate: ELF64

Inspect production `gpu_elf.cuh` layout and emission dependencies, validate ELF record sizes, then prepare a minimal single-TU object emission fixture using the production ELF kernels. Validate with `readelf -h -S -s -r`, link with a host C harness, and execute on CPU only after object correctness is established. Avoid claiming complete compiler functionality from a handcrafted IR fixture.
