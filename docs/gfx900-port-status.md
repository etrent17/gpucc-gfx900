# gfx900 Port Status

## Purpose

This document records what has actually been implemented and hardware-validated in the AMD gfx900 port. It separates demonstrated behavior from planned work so that the repository does not imply support beyond the current test frontier.

## Delivery status

Functional acceptance for Stages 1 through 4 is complete. Delivery of a tagged, installable release is tracked separately in [gfx900-mvr-plan.md](gfx900-mvr-plan.md), which defines the MVR scope, the fourteen release blockers found by auditing the tree against release criteria, the pinned toolchain and libc header surface, the measured limits, and the fifteen release validation gates.

Read this document with one qualification in mind: every "passed" below means passed on the single reported hardware configuration, as reported by the hardware operator. It does not imply that packaging, installation, failure reporting, or use from an installed prefix has been validated. Those properties are currently unproven, and the MVR plan exists to prove them.

Sequencing of remaining work is defined by the MVR plan, not by the "Next work" section at the end of this document.

## Target configuration

The active target is **Radeon Pro WX 9100 (gfx900)** through HIP/ROCm. The physical test boards originated as AMD Instinct MI25 boards and have been flashed with a WX 9100 VBIOS. The operating system and HIP stack therefore expose the devices as WX 9100-class gfx900 hardware, and that is the configuration claimed by this port.

The work has been performed incrementally on the Stage 2, Stage 3 and Stage 4 port branches. A preserved Stage 2 recovery branch exists at `checkpoint/gfx900-stage2`.

## Stage 1 — gfx900 toolchain proof

**Result: passed.**

The initial gate established that the target was usable before GPUCC source changes began.

Validated on hardware:

- Linux/HIP runtime enumerates the target device.
- HIP compiler accepts an explicit `gfx900` offload target.
- Device allocation and host/device copies work.
- A vector-add kernel loads and executes correctly.
- Results are copied back and verified on the CPU.
- Repeated fresh-process executions succeeded.

The validated smoke source was subsequently committed into the repository as `tests/hip_smoke.cpp`.

## Stage 2 — AMD build/runtime path

**Result: functional acceptance gate passed.**

Stage 2 established reusable AMD infrastructure while keeping the existing CUDA compiler path available as the reference.

### Portable runtime

`src/gpu_runtime.cuh` introduced a backend boundary for:

- allocation and release;
- host-to-device and device-to-host copies;
- device synchronization and last-error handling;
- device enumeration, selection and properties;
- later extended with device-to-device copies;
- pinned host allocation;
- event creation, recording, synchronization, timing and destruction;
- current-device queries;
- backend-specific shared-memory preference handling.

Focused runtime tests passed repeatedly on gfx900.

### First original GPUCC kernel

The existing `k_link_matched_braces` structural-indexing kernel was selected because it performs real compiler work without requiring the complete CUB-dependent indexer.

The test validated:

- the original production kernel on gfx900;
- 32-bit and 64-bit keys;
- 300 matched brace pairs;
- unmatched braces;
- matches crossing thread-block boundaries;
- exact CPU verification of every output.

This satisfied the Stage 2 functional gate: **existing GPUCC device code executed correctly on gfx900**.

### Permanent shared-source cleanup

Temporary extraction machinery was removed. Token definitions and the brace kernel were moved into shared headers used by both production code and focused tests, ensuring the HIP test exercises the same implementation as GPUCC.

The validated Stage 2 checkpoint is commit `74d79e6f0aab7e85c91e80344281cefaf8067821` and is preserved by `checkpoint/gfx900-stage2`.

## Stage 3 — frontend bring-up

**Result: Stage 3 functional acceptance passed on WX 9100/gfx900, based on reported hardware fixture results.**

### Stage 3.1 — dependency audit

The production preprocessor was audited before modification. At the time it contained approximately 12.6K lines, 41 GPU kernels, 22 CUB DeviceScan references, direct CUDA runtime/event calls, NVIDIA PTX memory-ordering instructions, and numerous warp32 assumptions.

The audit identified four major portability boundaries:

1. CUDA runtime operations.
2. CUB prefix scans.
3. NVIDIA warp32 collectives on AMD wave64.
4. CUDA-specific resource/performance hints.

See `docs/stage3-preprocessor-audit.md`.

### Stage 3.2 — extended runtime

The runtime boundary was expanded and hardware-tested for the operations required by the preprocessor and Host VFS. Existing Stage 2 tests continued to pass.

### Stage 3.3 — CUB to rocPRIM scans

`src/gpu_scan.cuh` introduced portable exclusive-scan operations.

Hardware tests covered boundary sizes around 32- and 64-lane execution and a large multi-block case. Both ordinary exclusive sums and GPUCC's order-dependent DFA transition composition were compared against CPU reference results.

This validated the primitives required to replace the preprocessor's 22 CUB scan references.

### Stage 3.4 — logical 32-lane collectives

`src/gpu_group32.cuh` established a logical 32-lane compatibility boundary over gfx900's 64-lane wavefront.

Focused hardware tests validated:

- logical lane selection;
- 32-bit ballot masks;
- all-true/all-false voting;
- lane broadcasts;
- arbitrary lane shuffles;
- shared-memory visibility;
- isolation of two logical 32-lane groups inside a 64-thread wavefront.

The implementation is correctness-first. It is not yet a performance-optimized AMD subgroup layer.

### Stage 3.5a — common header

The production common header was routed through the shared runtime. Device information, hashing, string utilities, identifier classification, token definitions and DFA behavior were tested on gfx900.

### Stage 3.5b — Host VFS

Host VFS allocation, pinned staging memory, slab reuse, device upload and cleanup were moved to the portable runtime boundary and hardware-tested.

HIP `nodiscard` warnings exposed previously ignored cleanup return values; those paths were changed to use checked error handling.

### Stage 3.5c — production preprocessor portability

The production preprocessor was converted incrementally rather than by broad source translation.

Completed work includes:

- all 22 CUB DeviceScan calls routed through `gpu_scan`;
- direct allocation/copy/memset/event operations routed through the portable runtime;
- device-to-device transfers supported;
- NVIDIA PTX acquire/release loads/stores replaced on HIP by portable atomic acquire/release operations;
- CUDA shared-memory carveout requests routed through the backend boundary;
- CUDA 32-bit ballot/shuffle/all synchronization paths routed through the logical 32-lane compatibility layer;
- `match_any` provided through a correctness-first logical-32 implementation;
- runtime return values checked.

The full production preprocessor translation unit now compiles for `gfx900`.

#### Remaining compile warnings

Four kernels currently fail to meet CUDA-derived occupancy targets under AMD compilation:

- `k_vfs_fold_tmpl_ifs`: desired 16 waves/EU, compiler reports 4.
- `k_pp_skeleton_fast`: desired 2, compiler reports 1.
- `k_pp_skeleton`: desired 2, compiler reports 1.
- `k_pp_expand_misses`: desired 16, compiler reports 4.

These warnings do not prevent compilation. They are retained for later resource/performance tuning instead of changing launch assumptions before correctness is established.

### Stage 3.5d — first real preprocessing execution

**Result: passed.**

A controlled C fixture is now sent through the real production path:

```text
C source file
    ↓
HostVfsBuilder
    ↓
GpuVfs upload
    ↓
run_gpu_preprocessor()
    ↓
WX 9100 / gfx900
    ↓
preprocessed source copied to CPU
    ↓
content verification
```

The fixture exercises an object-like macro, a function-like macro and conditional preprocessing. The test verifies that active output is present and macro names, directives and the inactive branch have been removed/expanded as expected.

A reported successful run took approximately **132 ms**. This is recorded only as a bring-up observation. The test target is built with `-O0`, includes initialization work, and the compatibility code has not been optimized.

### Stage 3.5e — broader preprocessor correctness

**Result: passed on WX 9100/gfx900.**

Focused production-path fixtures now cover object-like and function-like macros, nested expansion, conditional directives, `defined()`, `#undef`, macro redefinition, local includes, include guards, `#pragma once`, cross-file macro expansion, stringification, token pasting, directive-looking comments and strings, escaped characters, and multiple translation units.

The complete focused Stage 3.5e suite was then run repeatedly for 10 iterations. All iterations passed with no reported HIP errors, hangs, corruption, or device resets. One initial token-pasting test failure was traced to a whitespace-sensitive host assertion; the GPU output contained the correctly pasted identifier and the assertion was corrected without changing production preprocessor code.

Stage 3.5e is therefore complete. Performance/occupancy tuning remains intentionally deferred until broader frontend correctness is established.

### Stage 3.6 — production lexer

**Result: passed on WX 9100/gfx900.**

The production lexer was routed through the shared runtime and scan abstractions. Its ordered DFA scan and token-count prefix sum now use `gpu_scan`; allocation, copies, memset, events/timing, and shared-memory preference use `gpu_runtime`. A dedicated gfx900 compile target passes.

A focused execution fixture feeds known preprocessed C through the actual production lexer and CPU-verifies the complete token stream: token kinds, source offsets/lengths, integer literal values, flags, and the trailing `TK_EOF` emitted from the production NUL TU separator. The verified fixture passed on WX 9100/gfx900.

### Stage 3.7 — structural indexer portability and validation

The production structural indexer is approximately 402 lines. The audit identified existing CUB block reductions/scans inside kernels, two device-level exclusive scans, radix sorting of TU EOF indices, radix sorting of structural key/value pairs, and direct CUDA allocation/event/memory operations. No separate lexer-style warp shuffle/ballot/PTX dependency was identified in this file.

Portable radix-sort and block-reduce/exclusive-scan boundaries were introduced and CPU-verified on gfx900. The production structural indexer was routed through these boundaries and compiled for gfx900. A production lexer + structural-indexer fixture passed CPU reference checks for TU token ranges, brace depth, and matching brace indices.

### Stage 3.8 — integrated frontend

**Result: functional acceptance passed on the reported WX 9100-class gfx900 hardware.**

- **3.8a:** Host VFS, production preprocessor, lexer, and structural indexer executed together on one controlled C translation unit.
- **3.8b:** Expanded the fixture to check the complete expected token sequence, kinds, spellings, integer literal values, flags, source bounds, TU range, NUL-separated EOF, and structural depth/matches.
- **3.8c:** A separate two-TU fixture exercised a shared guarded header, independent per-TU macro values, nested braces, token ranges, and separate EOF markers.
- **3.8d:** User reported 10 consecutive passing executions of each integrated fixture (20/20 total), followed by passing builds and executions of all 12 regression targets: scan, group32, four preprocessor fixtures, lexer, sort, block, indexer, and both integrated frontend fixtures.

The acceptance record is based on user-reported physical-hardware execution; the GitHub integration itself cannot independently run the HIP tests on that host. No numerical performance claims follow from these correctness-first `-O0` fixtures. Kernel logs and detailed ROCm/toolchain version output were not supplied with this final report, so absence of GPU reset events cannot be independently certified.

**Stage 3 exit boundary:** Focused integrated frontend correctness and repeated execution are demonstrated. Dedicated chunk/block-boundary stress, broad C-language conformance, complete CUDA hardware regression, Architecture D HIP backend, x86-64 object generation, and end-to-end C compilation remain unproven. At the Stage 3 exit boundary, the HIP full compiler build was not yet supported by the Makefile.

## Stage 4 — production Architecture D acceptance (2026-12-29)

**Result: passed on the reported WX 9100-class gfx900 hardware.** The default HIP build links the production frontend, Architecture D and CLI. The GPU pipeline produces x86-64 ELF objects for host linking and CPU execution.

- Clean default build and CLI help passed.
- Constant return, arithmetic, local initialization and same-TU calls returned 42 through the host harness after diagnostic synchronization was removed.
- External helper relocation and host linking, plus production two-TU compilation and linking, passed.
- Full-participation warp32 and masked divergence/reconvergence (64 launches) passed. The validated unsuffixed HIP implementation is enabled by default via GPUCC_ARCH_D_EXPERIMENTAL_DIVERGENCE; shuffles require participating source lanes and do not implement arbitrary CUDA mask synchronization.
- Stage 2/3 regression targets and selected Stage 4 primitives, IR, ELF, arithmetic, local and relocation targets passed, as reported by the hardware operator.
- Unsupported Architecture A was rejected with exit 127.
- The standalone call diagnostic is excluded from acceptance because it skips production deferred-function signature resolution; production calls passed.

Acceptance is focused, not full C99/GNU-C conformance, daemon validation, large-codebase support or performance certification. CUDA is not a supported production backend in this fork. Existing occupancy warnings and correctness-first -O0 production build remain; no AMD benchmark claims are made. Exact ROCm version and complete logs were not captured in this record.

## Known unproven properties at the Stage 4 boundary

Recorded here because acceptance did not address them, and because a release depends on them:

- **Version identity.** The binary does not report a version, so a build cannot be tied to a commit or a release.
- **Failure reporting.** Backend error codes are not aggregated or surfaced, so a failed function can yield an object that is silently incomplete rather than a nonzero exit.
- **Installed use.** The builtin include lookup resolves relative to the executable and falls back to a CWD-relative path, so behaviour from an installed prefix is unverified.
- **Output determinism.** Arena allocation and scheduling use atomics and work stealing; byte-identical output across runs has not been measured.
- **Limits.** Maximum compiling TU size, minimum VRAM, and behaviour at the internal caps (`MAX_SYMS_TU`, `max_deferred`, `MAX_TYPES_TU`) have not been measured.
- **Host surface.** The builtin include set is a seven-header freestanding subset, so hosted C library use depends on the host's libc headers being parseable; no validated distribution/glibc range is recorded.
- **Attribution.** `LICENSE` does not currently preserve the upstream copyright notice.

## Next work

Sequenced by [gfx900-mvr-plan.md](gfx900-mvr-plan.md), not by this document.

**Release-blocking.** Version identity and `--version`; backend error aggregation with a documented exit-code contract and no silently incomplete objects; correct builtin include resolution from an installed prefix with `install`/`uninstall` targets; a `--diagnose` self-test; upstream attribution restored in `NOTICE` and `LICENSE`.

**Then, before tagging.** Pinned toolchain and libc header surface; removal of the stray `.agsync/` artifact and quarantine or annotation of CUDA-era reference material; determinism and limit measurements; the documentation set, including the currently undocumented `GPUCC_*` environment variables; a captured validation bundle attached to the release.

**Explicitly outside this release.** Daemon support. The resident daemon is Stage 3-validated only, changes process working directory per request, retains GPU state between requests, and listens on an unauthenticated uid-derived socket path. It is recorded as unsupported in the MVR plan and should be re-admitted only after concurrent-client and credential validation at Stage 4 depth.

**Post-release.** Broader C99/GNU-C conformance, real codebases, occupancy and performance tuning, a self-hosted CI runner, and a self-contained libc header subset.
