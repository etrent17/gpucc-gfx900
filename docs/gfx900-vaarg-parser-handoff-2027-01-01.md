# gfx900 va_arg parser fault — handoff

**Date:** 2027-01-01 (UTC)
**Host:** `ollama`, native ROCm/HIP, `GPU_ARCH=gfx900` (WX 9100-class, MI25 boards reflashed)
**Directive status:** **BLOCKED** — regression reproduces, root cause not established, no fix written.
**Next gate (Linux 7.2 kernel build): CLOSED** by the directive's own stop rule.

---

## 1. Where the work lives

| Item | Value |
|---|---|
| Repository | `etrent17/gpucc-gfx900` |
| Working branch | `test/gfx900-vaarg-loop-repro` |
| Branch tip (pushed) | `6e55b369bbd1ce6463a4dcf78749fa2ae0c19a7d` |
| Original tested HEAD | `0b12250041c7ee5056f49da7786a9837a278a707` |
| Host checkout | `/opt/gpucc-gfx900` (root-owned; use `git -c safe.directory=/opt/gpucc-gfx900` as non-root) |
| Docker | none in this loop |

Commits after the tested HEAD, newest last:

| Commit | File | Kind |
|---|---|---|
| `c4c3b65` | `tests/run-vaarg-parse-differential.sh` (new, +165) | test-only differential harness |
| `7ccbdc5` | `src/gpu_func_codegen.cuh` (+10) | diagnostic guard on `env->types[vtid]` (`err_code = -97`) — **had no effect** |
| `0e8b668` | `src/gpu_decl_pass.cuh` (+15/−1) | breadcrumbs `0x15/0x16/0x17` inside `parse_type_name`, `#ifdef GPUCC_PARSE_BC` — **masked the fault** |
| `5f36641` | `src/arch_d.cu` (+10) | host-side `[PARSE-PTR]` dump of all parse-kernel buffers, `GPUCC_PARSE_DEBUG` only |
| `6e55b36` | `src/gpu_func_codegen.cuh` (+8) | `GPUCC_VAARG_SKIP_TYPENAME` bisection define — **resolver exonerated** |

None of these is a fix. All `src/` changes are diagnostics, three of them behind defines or debug guards.

**Binaries (sha-256):**

| Binary | sha-256 | Note |
|---|---|---|
| pinned baseline | `9fa997c9761b78661c1566ccf402ad85cf15035ed2d3daaf57ef42fbbc57dabd` | `logs/vaarg-pinned-build.bJQxbe/build/gpucc-gfx900`, built from `0b1225` |
| ordinary host build | `385e7ef0e2a8558426721a0c30711123b3cfb831093769bc5074f513555b215e` | `./build/gpucc-gfx900`; used by the *older* logs, **not** comparable |
| guard candidate | `d755cea7e6eca5a29214774dfc2567f9970b964478f7224db5ca703931113736` | `logs/vaarg-candidate-build.VPbkXe` |

> Comparability rule: any result produced by `385e7ef0…` (the historical controls) must **not** be pooled with pinned results. Only `9fa997…` or a candidate built from the same compiler source counts.

---

## 2. Reproducer

Target fixture (function name matters: the pinned runner greps for it):

```c
#include <stdarg.h>
int vaarg_discard_while(int n, ...) {
    va_list ap;
    va_start(ap, n);
    int i = 0;
    while (i < n) {
        va_arg(ap, int);
        ++i;
    }
    va_end(ap);
    return n;
}
int main(void) { return 0; }
```

Matched control = same file with only the builtin statement replaced:
`sed 's/^        va_arg(ap, int);$/        int value = i + 1; (void)value;/'`

Runner: `tests/run-vaarg-loop-discard-min.sh` — 4 rounds, alternating order, one fresh compiler process per attempt, `timeout 600s`, `--profile`, `GPUCC_PARSE_JOB_DEBUG=1`, `GPUCC_TRACE=1`, nine parser overrides cleared. It records `rc`, `target_began`, `serialized_complete` and requires non-empty output.

**Baseline reproduction (pinned binary):**

```bash
(
  set -e
  cd /opt/gpucc-gfx900
  test "$(git rev-parse HEAD)" = 0b12250041c7ee5056f49da7786a9837a278a707
  bin="$PWD/logs/vaarg-pinned-build.bJQxbe/build/gpucc-gfx900"
  printf '%s  %s\n' 9fa997c9761b78661c1566ccf402ad85cf15035ed2d3daaf57ef42fbbc57dabd "$bin" | sha256sum -c -
  GPUCC_BIN="$bin" bash tests/run-vaarg-loop-discard-min.sh
)
```

Original pinned result: **7/8 rc=1**, only `4-discard` passed.

---

## 3. The fault itself

```
[PARSE-JOB] begin diag=0 slot=0 jid=0 tu=0 sym=2 name=vaarg_discard_while type=18 body=[16,58] tok_len=43
grid=[32,1,1] workgroup=[32,1,1] private_seg_size=88968, group_seg_size=5072
Memory Fault Error [host: ollama, GPU index: 0, faulting addr: 0x…,
  kernel: void k_arch_d_parse_to_ir<false, false>( … )]
[GPU ERROR] src/arch_d.cu:6328: an illegal memory access was encountered
```

- `arch_d.cu:6328` is the `GPU_CHECK(synchronize())` **immediately after the target job's `<<<1,32>>>` launch**; `6327` (`last_error`) passed, so the launch was accepted and the access faulted during device execution.
- `serialized_complete=no` is a **consequence** of that abort, not independent evidence.
- Faulting addresses carry a **constant low offset per binary** (`…47b000` / `…439000` pinned; `…4a3000` in BC builds). Deterministic indexed access, not a random pointer.

---

## 4. Established by measurement

| Finding | Evidence |
|---|---|
| Fault requires the `va_arg` builtin | matched no-builtin control **0/3** vs target **3/3** |
| Harness state not required | `direct-jid0` (single `<<<1,32>>>`, no name kernel, no job loop) **2/3** |
| Type-agnostic → neither register-class tail | `int` 3/3, `double` 3/3 |
| `gen_assign(ap)` exonerated | `va_start(ap, n)` calls the same `gen_assign(depth+1)` on the same operand and passes in the no-builtin control |
| Type resolver exonerated | `GPUCC_VAARG_SKIP_TYPENAME` **4/6** vs plain **5/6** |
| Private footprint not over budget | probe `scratch-one` (1×32, 88968 B/thread) **PASS**, `scratch-two` **PASS** |
| `env->types[vtid]` bounds not the cause | `-97` guard candidate still **8/8** faults |
| Fault address not in any known pool | ~5 GB above `ts/vals_out/job_par_id/solo_ids/par_sched/def_static/par_ctrl/sm_heavy/heavy_armed/ir/scratch/bumps/meta/jobs/envs/ptr` |
| Not address-layout luck | heap layout identical in passing and faulting runs (`vals_out = ts_src + 0x3F000` in all four) |
| Tracing exonerated | `trace-off` **6/6** vs `trace-on` **5/6** |

### Eliminated (do not re-test)

`FuncScratch` pool sizing (`lpw2`/`lpw4` 3/3) · scratch reclaim (`noreclaim` 3/3) · `type_id` 18↔19 instability (both ids fault) · `env->types[]`/`vtid` · type resolver · private-memory footprint · `GPUCC_TRACE` · cross-dispatch harness state.

### Narrowed interval

Device-side execution, inside the `va_arg` branch of `gen_primary_builtin` (`src/gpu_func_codegen.cuh:3057-3072`), in code common to both the resolver and the skip arm — i.e. **`a.push(RAX)` / `a.pop(R10)`, the two `cur.match` calls, or the statement context the builtin is discarded in**. Not the type resolution, not the tails, not the frame size.

---

## 5. Open questions (in priority order)

1. **Is the loop context essential?** The directive claims standalone `va_arg` passes and only in-loop fails, but that has **never been verified on a matched binary**. A zero-build test is queued (see §6, step 1).
2. **`a.push` / `a.pop`.** Not yet bisected. Only `va_arg` does this among the builtins.
3. **`ltabs == nullptr` correctness bug (real, separate).** Eight of nine `parse_type_name` call sites pass a `LocalTypedefTable`; the `va_arg` site (`gpu_func_codegen.cuh:3065`) passes none. The resolver guards every use, so it is not a null deref — but `va_arg(ap, local_typedef)` will mis-resolve. Worth fixing on its own merits.
4. **The fault address is unattributable.** Every printed buffer has been excluded; the containing allocation is unknown (candidates not yet printed: `ParseTraceRec*`, `par_fallback`, driver-owned private/scratch).

---

## 6. Next steps

**Step 1 — zero-build, use the plain binary `logs/vaarg-abi-plain.RycjFk/build/gpucc-gfx900`.** Run 5 attempts each on four fixtures: straight-line two `va_arg` (no loop), braced `while`, `if` body, `for` body.

- straight **0/5** while/for fault → loop context essential → move the search to `gen_stmt`'s loop path.
- straight **also faults** → the directive's premise no longer holds → the discarded-value expression statement is the trigger and the loop is incidental.

**Step 2 — if step 1 says loop context matters:** bisect `gen_stmt`'s loop body handling.
**Step 3 — if step 1 says it does not:** push a `GPUCC_VAARG_NO_PUSHPOP` define (replace `a.push/RAX`+`a.pop/R10` with `a.mov_rr64(R10, RAX)`), A/B against plain.

**Step 4 — only after a cause is named:** write the fix, re-run the pinned regression *and* `tests/min_va_double.c` / the original `sum_va_double` fixture, and re-check the relevant controls with the candidate binary before claiming resolution.

---

## 7. Environment traps (cost hours if rediscovered)

1. **`PERM`** — `mktemp -d` creates mode 700; evidence dirs are unreadable by non-root. Always `chmod -R a+rX` at the end of a runner.
2. **`/dev/kfd` is `root:root 660`** — every hardware command needs root. The agent session is uid 1000 with no GPU access.
3. **`/opt/gpucc-gfx900` is root-owned** — `git` needs `-c safe.directory=/opt/gpucc-gfx900`.
4. **Literal `\n` bug** — an old `fprintf` emits `\n` as two characters, so lines get concatenated (`…env=<unset>\n[PARSE-BC] pools: …`). **Anchor-free greps only**: use `grep -o 'PARSE-PTR[^\\]*'`, not `grep '^\[PARSE-PTR\]'`.
5. **BC builds mask the fault** — `-DGPUCC_PARSE_BC=1` changed 2/3 → 0/3. Never judge regression status from a BC build.
6. **`GPUCC_PARSE_DEBUG=1` also masks it** — fault rate drops from ~11/12 to ~2/4, and at default `bdim=64` it dies early at `gpu_preprocess.cuh:11707` ("too many resources requested for launch"). With `GPUCC_PARSE_SINGLE_WARP=1` it proceeds.
7. **Geometry matters**: `GPUCC_PARSE_SINGLE_WORKER=1` (grid 1) → 0/3 faults; `GPUCC_PARSE_SINGLE_WARP=1` (bdim 32, grid>1) → 3/3. Use `SINGLE_WARP` for main-path reproduction.
8. **Core dumps regrow** — ~350 MB per crash, `core.gpu` 2.8 GB. Run with `ulimit -c 0`. (61 dumps / 17 GB were removed on 2027-01-01; they were the only crash snapshots.)
9. **`GPUCC_PARSE_BC` has no Makefile switch** — pass `HIPFLAGS="-O0 -std=c++17 -D…"` on the command line; a command-line `HIPFLAGS` overrides the `?=` and leaves `HIPDEFS` intact.
10. **`PIPESTATUS` needs bash** — the tool shell is `dash`, where `${PIPESTATUS[0]}` fails.

---

## 8. Useful log paths

| Path | Contents |
|---|---|
| `logs/vaarg-while-pair-20270101T014213Z.4SSOYz/` | original pinned failure set, 7/8 (mode 700) |
| `logs/vaarg-while-pair-20270101T025059Z.eZf04t/` | gate on guard candidate, 8/8 fault |
| `logs/vaarg-loop-discard-min-20270101T013436Z/` | earlier 64-thread fault, **non-pinned** binary (`385e7ef0…`) |
| `logs/vaarg-control-flow-20270101T013810Z/` | historical controls, **non-pinned**, exit-status only — not a valid control |
| `logs/vaarg-parse-differential-*` | 11-variant sweep (tally in `manifest.txt`) |
| `logs/vaarg-candidate-build.VPbkXe/` | guard candidate build |
| `logs/vaarg-bc-build.oOUc9c/`, `logs/vaarg-bc-run-*` | BC build + 99-record breadcrumb trails |
| `logs/vaarg-ptr-build.*`, `logs/vaarg-ptr-run-20270101T033301Z.607/` | `[PARSE-PTR]` dump |
| `logs/vaarg-abi-plain.RycjFk/`, `logs/vaarg-abi-skip.GqARPX/` | resolver A/B |
| `logs/vaarg-trace-ab-20270101T033840Z.607/` | trace A/B |
| `/tmp/gpucc-private-memory.*/status.log` | footprint probe |

---

## 9. Remaining uncertainty

- Where the illegal access actually lands (no printed buffer matches; driver-owned memory not printed).
- Whether the `while`/`for` context is required at all (unverified on a matched binary — step 1).
- Whether `a.push`/`a.pop` is the trigger (untested).
- Whether the intermittency is a race or a deterministic access whose target happens to be mapped on some runs — heap layout is identical across pass/fail, so it is *not* simple layout luck.
- Whether the fault also affects the original `sum_va_double` fixture on the current build (asserted in the directive, not yet re-verified).
- The `ltabs == nullptr` mis-resolution for typedef'd `va_arg` types is a genuine bug of unknown severity for real-world code.

---

## 10. Report summary (as required by the directive)

- **Branch / commit:** `test/gfx900-vaarg-loop-repro` @ `6e55b369bbd1ce6463a4dcf78749fa2ae0c19a7d`
- **Files changed:** `tests/run-vaarg-parse-differential.sh`, `src/gpu_func_codegen.cuh`, `src/gpu_decl_pass.cuh`, `src/arch_d.cu` — one test, four diagnostic edits, **no fix**
- **Root cause:** not established. **Narrowed interval:** `va_arg` branch of `gen_primary_builtin`, in code shared by the resolver and skip arms (`a.push`/`a.pop`, `cur.match`, or the discarded-statement context); private footprint, `types[]` bounds, resolver, tracing, pool sizing, reclaim, `type_id`, and harness state all excluded by measurement
- **Results:** pinned baseline 7/8 fail; guard candidate 8/8 fail; resolver A/B 5/6 vs 4/6; trace A/B 5/6 vs 6/6; footprint probe PASS; skip-regression still failing
- **Logs:** see §8
- **Uncertainty:** see §9
- **Gate:** blocked; Linux 7.2 kernel build not started