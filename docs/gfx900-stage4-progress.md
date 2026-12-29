# Stage 4 checkpoint — gfx900 Architecture D (2026-12-29 UTC)

## Baseline and scope

Repository `etrent17/gpucc-gfx900`; development branch `port/gfx900-stage4`, based on merged Stage 2/3 `master` commit `0fe1a9fce3a54d4499d071478100fe7581a7f04a`. Physical Instinct MI25 boards with WX 9100 VBIOS, identified as gfx900 under HIP/ROCm. Stage 1–3 results remain documented in `docs/gfx900-port-status.md`.

## Demonstrated Stage 4 progress

- Audited production Architecture D and dependencies (`docs/gfx900-stage4-backend-audit.md`).
- Added HIP diagnostic syntax and object compilation targets (`tests/arch-d-hip.mk`).
- Replaced CUB call-site dependencies under HIP with rocPRIM sort, scan and reduce adapters; CUDA retains CUB.
- Added Architecture D-scoped HIP runtime compatibility bridge for allocation, copies, events, streams, occupancy and device sleep.
- Adapted CUDA synchronization intrinsics to gfx900 wave64 with logical 32-lane shuffle widths and subgroup ballot extraction. Earlier diagnostic full-mask widening failed subgroup isolation; fixed and verified by dedicated fixture.
- Replaced PTX SM-ID read in the HIP branch with gfx900 hardware-ID field extraction. Independent test reported 64 distinct IDs, all within [0,127].
- User reported HIP `-fsyntax-only` compile passed with 83 warnings and zero errors.
- User reported full `-O0` HIP Architecture D object compilation succeeded: `build/arch-d-hip-gfx900.o`, 37 MB, host ELF64 x86-64 relocatable. **This is a HIP compilation artifact, not an x86-64 object emitted by GPUCC from C.**
- User reported passing independent wave32 test, Architecture D mask-adapter test, CU-ID range/coverage test, and extended full-participation shuffle/vote/reduction fixture. Initial extended reduction fixture incorrectly modeled out-of-range shuffle contributions; corrected and rerun successfully.
- Audited 208 sync-intrinsic call sites in six backend files: all use literal `0xFFFFFFFFu` masks. See `docs/gfx900-stage4-warp32-audit.md`.

## Explicitly not demonstrated

Production Architecture D kernel execution; branch-level active-lane participation under divergence; partial-mask correctness; heavy-function scheduler safety; generated x86-64 ELF object validity; linking/running GPUCC-compiled C programs; complete CUDA regression; optimized performance. Device compilation emitted occupancy-target warnings. Some HIP API return values remain unchecked (`nodiscard` warnings). All hardware results above are user-reported, not independently reproduced in CI.

## Immediate next gate

Test nonuniform predicates while all 64 wavefront lanes participate in collective calls. Then inspect divergent call-site control flow and add focused tests where necessary. Do **not** run production Architecture D until the wave64/warp32 participation contract is established. Preserve CUDA behavior and use incremental changes.
