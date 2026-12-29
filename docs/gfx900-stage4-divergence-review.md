# Stage 4.3 — Architecture D collective control-flow review (initial)

## Scope

Reviewed immediate surrounding source of the 208 synchronization-intrinsic call sites inventoried in `docs/gfx900-stage4-warp32-audit.md`. This is a **triage**, not proof of uniform execution.

## Initial findings

- `gpu_parse_lean.cuh` around lines 1681–1770: logical warp32 job loops use shuffle broadcasts, `continue` decisions, and a conditional `dual_mode` path. The two logical subgroups in one wave64 can process different jobs. This requires particular scrutiny because the current HIP adapter passes `~0ull` to native wave64 collectives.
- `gpu_ir.cuh` around lines 937 and 1221: separate warp32 job queues use shuffle broadcast followed by subgroup-dependent loop termination. One subgroup may leave while the other continues. The wave64 participation contract is not established.
- `arch_d.cu` around lines 2767–2792: another warp32 work loop broadcasts a job index and exits on exhaustion. Review independence of the two logical subgroups and all subsequent collectives.
- `arch_d.cu` around lines 83–87 and 409–413: ballot followed by conditional shuffle appears subgroup-uniform when its ballot result is shared by all lanes of the same subgroup, but the two halves can disagree. Native HIP full-wave masks still need scrutiny.
- `gpu_decl_pass.cuh` around lines 5271–5352: ballot-driven `break` and conditional branches can be subgroup-uniform yet differ across subgroups. The conditional `mode == 2u` ballot at line ~5351 is another review point.
- `gpu_elf.cuh` around lines 100–117: prefix/reduction helper routines contain shuffles; caller participation and handling of inactive lanes must be checked before execution.

## Correctness gate

All literal masks are `0xFFFFFFFFu`, but this is **not sufficient** to prove that both halves of a wave64 execute each collective together. Existing full-participation fixtures cannot cover independent warp32 loops. Do not treat the present `gpucc_arch_d_full_mask() -> ~0ull` implementation as production-ready.

Next action: design a bounded, independently checkable fixture that exercises two logical warp32 groups taking different loop counts and conditionally reaching collectives, with a host-side timeout. Before enabling production execution, replace or constrain native full-wave synchronization as required and verify with that fixture. Avoid broad algorithm rewrites until the test reproduces the exact behavior.
