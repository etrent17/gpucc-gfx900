# gfx900 Port Status

## Purpose

This document records what has actually been implemented and hardware-validated in the AMD gfx900 port. It separates demonstrated behavior from planned work so that the repository does not imply support beyond the current test frontier.

## Target configuration

The active target is **Radeon Pro WX 9100 (gfx900)** through HIP/ROCm. The physical test boards originated as AMD Instinct MI25 boards and have been flashed with a WX 9100 VBIOS. The operating system and HIP stack therefore expose the devices as WX 9100-class gfx900 hardware, and that is the configuration claimed by this port.

The work has been performed incrementally on the `port/gfx900-stage2` and `port/gfx900-stage3` branches. A preserved Stage 2 recovery branch exists at `checkpoint/gfx900-stage2`.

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

**Result: in progress. Production preprocessor and lexer gates have passed on WX 9100/gfx900; structural-indexer bring-up is next.**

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

### Stage 3.7 — structural indexer audit

The production structural indexer is approximately 402 lines. The audit identified existing CUB block reductions/scans inside kernels, two device-level exclusive scans, radix sorting of TU EOF indices, radix sorting of structural key/value pairs, and direct CUDA allocation/event/memory operations. No separate lexer-style warp shuffle/ballot/PTX dependency was identified in this file.

The next portability work should introduce/test rocPRIM-compatible block primitive and radix-sort boundaries before integrating them into the production indexer. The previously validated shared brace-linking kernel remains the final link stage reference.

## Regression state

After the first successful preprocessor execution, the existing gfx900 regression targets were reported passing:

- HIP smoke test;
- basic runtime test;
- extended runtime test;
- portable scan/DFA test;
- logical group32 test;
- common-header test;
- Host VFS test;
- shared brace-kernel test.

The production preprocessor compile target also succeeds with only the four occupancy warnings described above.

The CUDA Makefile command path has been dry-run and still emits the expected nvcc/gcc commands. A complete CUDA hardware build/execution regression has **not** yet been performed on this fork.

## Current support boundary

### Demonstrated

- HIP device code on gfx900.
- Portable runtime operations.
- rocPRIM prefix scans, including ordered DFA composition.
- Logical 32-lane collective behavior required by current preprocessor work.
- Host VFS GPU upload.
- Original GPUCC brace-linking kernel.
- Production GPU preprocessor compilation.
- One real, verified preprocessing fixture on WX 9100.

### Not yet demonstrated

- Full language-level preprocessor conformance beyond the focused Stage 3.5e fixture suite.
- Full structural-indexing pipeline on HIP.
- Architecture D on HIP.
- x86-64 object emission through the AMD path.
- End-to-end compilation of a C program through the AMD path.
- Existing large upstream codebases through the AMD port.
- Meaningful performance comparisons.

## Immediate next work

Stage 3.6 is complete. Begin Stage 3.7 with focused portability boundaries for the structural indexer's CUB block primitives and radix sorting. Test ordering, stability where relevant, temporary-storage behavior, and CPU reference results independently before production integration. Then port the remaining indexer runtime/scan operations and validate matching/depth metadata from real lexer output.

Performance optimization, including AMD-specific occupancy tuning and faster logical subgroup operations, should follow correctness rather than precede it.

## Working rules

- Preserve the CUDA path as the reference implementation.
- Keep the Stage 2 checkpoint recoverable.
- Prefer small, hardware-validated changes.
- Avoid broad mechanical rewrites of large compiler headers.
- Treat compile success, correctness and performance as separate gates.
- Do not claim general gfx900 support until the relevant compiler stages pass on actual hardware.
