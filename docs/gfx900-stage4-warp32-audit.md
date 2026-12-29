# Stage 4.3 — Warp32 call-site audit

Source inspection on `port/gfx900-stage4` after the extended full-participation fixture passed on gfx900.

| File | Sync-intrinsic call sites | Nonliteral mask arguments |
| --- | ---: | ---: |
| `src/arch_d.cu` | 25 | 0 |
| `src/gpu_decl_pass.cuh` | 160 | 0 |
| `src/gpu_ir.cuh` | 13 | 0 |
| `src/gpu_parse_lean.cuh` | 7 | 0 |
| `src/gpu_func_codegen.cuh` | 0 | 0 |
| `src/gpu_elf.cuh` | 3 | 0 |
| **Total** | **208** | **0** |

All 208 observed call sites supply literal `0xFFFFFFFFu`. This **does not establish** full active-lane participation: branch divergence, conditional calls, subgroup scheduling and early exits still require review. The HIP adapter currently uses a full wave64 mask internally and extracts logical warp32 ballot results. This is only valid when the participating wavefront lanes satisfy the underlying HIP intrinsic's synchronization requirements.

Hardware evidence so far: independent wave32 probe passed; Architecture D macro probe passed; extended full-participation fixture passed after correcting its reduction boundary reference; CU-ID fixture observed 64 distinct in-range IDs. Architecture D has compiled into a HIP host object with device code but has not executed.

Next gate: explicitly test nonuniform predicates across both logical subgroups while keeping all 64 lanes participating; then audit branch-level call-site participation before executing production kernels. Partial active masks and divergent collective calls are **not** validated by these tests.
