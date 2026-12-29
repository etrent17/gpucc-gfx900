# Stage 4.6 — Integrated IR-to-ELF acceptance

Target: MI25 hardware flashed with WX 9100 VBIOS, HIP gfx900.

## Verified by reported hardware tests

- `tests/arch_d_integrated_test.cu` ran production `k_arch_d_lower_x86` on handcrafted `IR_MOV_RI32 RAX, 42` and `IR_RET`.
- The same fixture passed the generated code arena into production `k_elf_layout_tus`, `k_elf_emit_tus`, and `k_elf_emit_funcs`, without supplying handcrafted machine-code bytes to ELF emission.
- The fixture verified metadata, ELF magic, and final machine-code bytes and wrote `build/arch-d-integrated-gfx900.o`.
- The host-link fixture `tests/arch_d_integrated_harness.c` was executed and the operator reported output `42`, matching the expected function result.

## Scope limits

This establishes a continuous **handcrafted IR -> GPU lowering -> GPU ELF64 object -> host linking -> CPU execution** path. It does not yet establish C-source parsing through Architecture D, relocation generation/resolution, or general-purpose compiler correctness. The experimental divergence HIP implementation remains in use and is not yet proven safe for arbitrary partial-lane collectives.

## Next acceptance gates

1. Produce a relocation-bearing x86-64 ELF object from GPU IR, inspect `.rela.text` with `readelf`, link and execute.
2. Connect validated Stage 3 C frontend output to Architecture D and run a minimal C program end to end.
3. Re-run existing frontend and backend hardware regressions before merge.
