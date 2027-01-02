# Stage 5 parser breadcrumb handoff — 2026-12-31 08:15 UTC

## Checkout and hardware

- Repository: `etrent17/gpucc-gfx900`
- Branch: `diag/gfx900-private-memory`
- Remote head at handoff start: `4585aa209fc8533bf8fa658007cbf94a8e61f33d`
- Host checkout used for hardware runs: `/opt/gpucc-gfx900`
- GPU: MI25, gfx900, PCI BDF `0000:03:00.0`, host GPU[0], renderD128.
- Host ROCm: 7.14.0.
- Work is running on the host checkout; no Docker is involved in the current test loop.

## Current result

The uncalled variadic parser case now reproduces the intermittent illegal access with the expanded fixture, but the breadcrumb-storage change altered the observed timing:

- Before host-mapped breadcrumb storage, the 18-function case failed in 4/5 runs at `src/arch_d.cu:6159`; one run passed.
- The first device-memory ring could not be copied after the illegal access. Both counter and ring copies returned `an illegal memory access was encountered`.
- After switching the breadcrumb ring to host-mapped memory (commit `4585aa2`), the same 18-function grid=2 test passed 5/5.
- The latest runs still reported `par_funcs=0`. They did not exercise parallel-function work, so the worker-filter change is not validated as a fix.
- No root cause has been identified yet. The pass after instrumentation may mean the timing changed or the fault remains intermittent.

The latest result directory was:

`logs/min-va-parallel-phase1-jid0-20261231T081537Z`

Keep the existing `logs/` and other untracked evidence intact.

## Diagnostic changes on the branch

- `00a7b95`: early return for inactive phase-one workers before scratch initialization, gated by `GPUCC_PARSE_PHASE1_JID`.
- `ed7c395`: tracked minimal variadic fixture `tests/min_va_nocall.c`.
- `168079b`: expanded variadic fixture `tests/min_va_parallel.c` with 18 functions and a five-run grid=2 test.
- `05fa911`: bounded `GPUCC_PARSE_BC` breadcrumbs in `src/arch_d.cu` and `src/gpu_func_codegen.cuh`, including function-entry, variadic setup, parameter-bind, body, and variadic builtin markers. Prints parser pool addresses and capacities.
- `4585aa2`: writes breadcrumbs into host-mapped memory so the host can inspect them after a GPU fault without a device-to-host copy in the poisoned context.
- The direct scalar `hipMemcpyFromSymbol` call-site probe passed on the MI25 in commit `e8213de`.

## Next step

Run the instrumented 18-function case 20 times. If the fault returns, collect the first failing run's:

1. `[PARSE-BC] pools:` line
2. `[PARSE-BC] count=...` and all breadcrumb records
3. `[GPU ERROR]` line and adjacent log lines

If all 20 pass, repeat the same test with the preserved pre-instrumentation binary using `GPUCC_BIN=./build/gpucc-gfx900.pre-bc.bak` to check whether the instrumentation changed the race timing.

## Host commands

```bash
cd /opt/gpucc-gfx900
git pull --rebase origin diag/gfx900-private-memory
make hip-compiler-build HIPFLAGS="-O0 -std=c++17 -DGPUCC_PARSE_BC"
bash tests/run-min-va-parallel-phase1-jid0-20x.sh
```

If the instrumented 20-run case passes, run:

```bash
GPUCC_BIN=./build/gpucc-gfx900.pre-bc.bak bash tests/run-min-va-parallel-phase1-jid0-20x.sh
```

The agent environment does not have the host checkout or MI25, so these hardware runs must be performed from `/opt/gpucc-gfx900`.
