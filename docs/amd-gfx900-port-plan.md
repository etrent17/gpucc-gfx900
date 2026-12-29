# AMD gfx900 Port Plan

## Goal

Port gpucc to an AMD HIP/ROCm backend for gfx900, with current development and validation targeting Radeon Pro WX 9100-class gfx900 hardware. Keep the existing CUDA path buildable while developing the AMD path.

gpucc already contains the compiler pipeline: a host-side virtual file system, GPU preprocessing and lexing, structural indexing, C parsing, x86-64 code generation, and ELF object emission. The principal porting work is the GPU runtime, kernels, GPU-library dependencies, and architecture-specific assumptions. See [architecture.md](architecture.md).

## Current baseline

The port has progressed through the Stage 1 and Stage 2 gates and into Stage 3 frontend bring-up. The portable runtime, rocPRIM scan boundary, logical 32-lane compatibility layer, Host VFS path, and production GPU preprocessor now compile for gfx900. The focused Stage 3.5e production preprocessor correctness suite has passed repeatedly on the WX 9100 target, including macros, conditionals, includes/guards, `#pragma once`, stringification/token pasting, lexical edge cases, and multiple translation units. Stage 3.6 lexer bring-up is next. See [gfx900-port-status.md](gfx900-port-status.md) for the validated status.

The main compatibility risk is the MI25 software stack: gfx900 is not in AMD's current officially supported ROCm GPU list. Prove a HIP toolchain can compile and execute on the card before porting the compiler.

## Staged plan

### Stage 1 — Prove the gfx900 toolchain

Establish a repeatable Linux environment and run a small HIP smoke test on the MI25. Do not begin the compiler port until this passes.

Detailed goals and acceptance criteria are below.

### Stage 2 — Add an AMD build/runtime path

Add a HIP build path while preserving CUDA. Separate backend selection from GPU architecture selection (for example, `BACKEND=hip` and `GPU_ARCH=gfx900`). Replace CUDA runtime use with HIP equivalents and identify dependencies that need HIP/rocPRIM equivalents, starting with the CUB radix sort. Avoid broad mechanical conversion until the smoke test and dependency inventory are known.

**Pass condition:** a small gpucc GPU kernel builds and executes on gfx900 through the new path.

### Stage 3 — Bring up frontend stages incrementally

Port and validate the shared frontend in this order:

1. Runtime setup, buffers, copies, and a minimal kernel.
2. Preprocessor.
3. Lexer and token output.
4. Structural indexing and sorting.

Audit NVIDIA warp-size assumptions, shuffles, ballots, barriers, atomics, scans, and shared-memory behavior. gfx900 uses a 64-lane wavefront, so assumptions that are implicit in CUDA code need explicit review.

**Pass condition:** focused tests for each stage pass on gfx900, with outputs checked against known-good fixtures or the existing CUDA path.

### Stage 4 — Bring up the main compiler backend

Port Architecture D first because it is gpucc's default backend. Defer experimental backends A–C until D works. Retain the x86-64 encoder, ELF emitter, host VFS, and CPU-side support code where they compile and behave correctly under the HIP toolchain.

**Pass condition:** compile and run a small C program on the MI25; compare behavior and generated object details against GCC.

### Stage 5 — Validate broader correctness

Run the existing C99, kernel-feature, and inline-assembly tests. Then add small multi-file projects and selected real codebases. For failures, reduce the case and distinguish compiler bugs from toolchain/runtime limitations.

**Pass condition:** all supported tests pass repeatedly, without unexplained output differences, hangs, or GPU memory errors.

### Stage 6 — Benchmark and document support

Measure cold and warm compile time on the MI25 and compare with GCC on the same host. Record generated-program performance, VRAM use, and the exact OS, kernel, driver, and HIP/ROCm versions. State clearly which combinations were tested and which remain unsupported.

**Pass condition:** the README and benchmark notes report reproducible results and limitations; they do not imply support beyond tested configurations.

## Stage 1 — Detailed goals

### 1. Choose and record the test environment

Use the Linux system that is intended to run the MI25: bare metal, or a Linux VM with the MI25 passed through. Do not use a Windows guest for this check.

Record:

- Distribution and release.
- Kernel version.
- MI25 PCI ID and whether the flashed WX 9100 BIOS is in use.
- AMD kernel driver and firmware details.
- ROCm/HIP package or container image and version.
- Whether the test is bare metal, containerized, or in a VM.

Keep the environment unchanged during the initial test so results can be reproduced.

### 2. Confirm device and runtime visibility

Confirm that Linux sees the card and that the HIP runtime can enumerate it. Capture the output from the available device/runtime tools, including the reported GPU name and architecture. For container or VM use, also record the device nodes and permissions that the runtime needs.

**Goal:** identify the device as gfx900 and separate device-enumeration problems from compiler-target problems.

### 3. Confirm the compiler can target gfx900

Check the installed HIP compiler version and whether it accepts gfx900 as a target. Compile a tiny source explicitly for gfx900 rather than relying on automatic GPU detection.

**Goal:** get a successful device-code build for the MI25. A successful host-only compile does not count.

### 4. Run a minimal HIP runtime test

Use a small test program that:

1. Enumerates the MI25 and verifies the reported architecture.
2. Allocates device memory.
3. Copies input data to the card.
4. Launches a simple vector-add or equivalent kernel.
5. Copies results back and checks every result on the CPU.
6. Reports HIP errors and exits nonzero on failure.

Run it more than once, including a fresh process each time. Save the source, exact build/run commands, and full output with the test notes.

**Goal:** prove compilation, loading, kernel launch, memory transfer, and correct execution—not just that the card appears in a device list.

### 5. Check basic stability

Repeat the test enough to catch intermittent initialization or execution failures. Note temperature and power behavior if readily available, but do not set a performance target for this stage.

**Goal:** no intermittent HIP errors, hangs, incorrect results, or device resets.

### Stage 1 acceptance gate

Stage 1 passes only when all of these are true:

- The chosen Linux environment consistently enumerates the MI25 as gfx900.
- The installed HIP compiler builds device code for gfx900.
- The runtime launches the kernel and returns correct results on repeated runs.
- The exact environment and commands are recorded well enough to reproduce the result.

If any item fails, stop before changing gpucc. Record the failure and resolve the toolchain, driver, device-access, or virtualization issue first. If no workable HIP/ROCm stack can run this test on gfx900, reassess the target before investing in the compiler port.

## Working practices

- Keep CUDA builds and tests available as a reference.
- Make porting changes in small, stage-specific commits.
- Preserve the upstream license and notices.
- Track compiler correctness separately from performance.
- Do not claim gfx900 support until the relevant tests pass on actual MI25 hardware.
