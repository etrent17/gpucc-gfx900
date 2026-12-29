<p align="center">
  <img src="assets/amd-gfx900.jpeg" alt="gpucc gfx900 — AMD HIP/ROCm port" width="100%">
</p>

<p align="center">
  <strong>Experimental AMD gfx900 / HIP port of gpucc, currently brought up on Radeon Pro WX 9100.</strong>
</p>

<p align="center">
  <a href="LICENSE"><img src="https://img.shields.io/badge/license-MIT-blue.svg" alt="MIT License"></a>
  <img src="https://img.shields.io/badge/backend-HIP%20%2F%20ROCm-orange" alt="HIP / ROCm">
  <img src="https://img.shields.io/badge/target-gfx900-red" alt="gfx900">
  <img src="https://img.shields.io/badge/status-port%20in%20progress-yellow" alt="Port in progress">
</p>

---

# gpucc-gfx900

This repository is an **AMD gfx900 / HIP port of the original [gpucc](https://github.com/kriskowal/gpucc) project**. gpucc is an experimental C99 / GNU-C compiler whose preprocessing, lexing, structural indexing, parsing, optimization, x86-64 code generation, and ELF emission are designed to execute on the GPU.

The goal of this fork is to preserve that compiler architecture while bringing the GPU pipeline up on AMD Vega 10 through HIP/ROCm. The CUDA implementation remains the reference path; the AMD work is being developed incrementally and validated on real hardware before later compiler stages are ported.

> [!IMPORTANT]
> This is an active port, **not a claim of complete gfx900 compiler support**. The runtime and first frontend stage are working, but the lexer, complete structural-indexing pipeline, Architecture D backend, and end-to-end compiler have not yet been validated through HIP.

## Tested hardware

Current development and hardware validation use **Radeon Pro WX 9100 / gfx900** as reported to the software stack.

The physical boards used for bring-up originated as AMD Instinct MI25 boards and are flashed with a WX 9100 VBIOS. Because the firmware, driver and HIP runtime expose the cards as WX 9100-class gfx900 devices, **WX 9100 is the configuration this port is currently being built and tested against**.

The port should not yet be interpreted as validation of every Vega 10 board, firmware combination, ROCm release, or operating environment.

## Current status

| Area | gfx900 status |
|---|---|
| HIP compiler targeting gfx900 | **Validated** |
| HIP device enumeration and kernel execution | **Validated** |
| Portable CUDA/HIP runtime boundary | **Validated** |
| Memory allocation/copies/events/pinned memory | **Validated** |
| Original GPUCC device kernel | **Validated** |
| Host VFS upload path | **Validated** |
| CUB/rocPRIM portable prefix scans | **Validated** |
| Ordered DFA monoid scan | **Validated** |
| Logical 32-lane collectives on wave64 | **Validated** |
| Production GPU preprocessor compilation | **Validated** |
| Real GPU preprocessing on WX 9100 | **Validated — focused macro/include/multi-TU fixtures** |\n| Integrated frontend (VFS → preprocessor → lexer → indexer) | **Validated — single- and two-TU fixtures, 20/20 repeated executions** |
| Production lexer | **Validated — focused fixtures and integration** |
| Production structural indexer | **Validated — focused fixtures and integration** |
| Architecture D compiler backend | Not yet ported/validated |
| End-to-end C → x86-64 object compilation | Not yet available through HIP |

See [docs/gfx900-port-status.md](docs/gfx900-port-status.md) for the detailed bring-up record.

## What has actually run on gfx900

The production Host VFS, preprocessor, lexer, and structural indexer have now passed integrated single- and two-TU correctness fixtures on WX 9100-class gfx900 hardware. The user reported 10 consecutive passes of each fixture (20/20) and a subsequent passing 12-target regression suite.

The fixture exercises:

- object-like macro definition and expansion;
- function-like macro expansion;
- conditional preprocessing with `#if`, `#else`, and `#endif`;
- VFS upload to the GPU;
- GPU preprocessing through the ported production code;
- device-to-host retrieval and validation of the resulting C source.

An observed run completed in approximately **132 ms**, but this is **not a benchmark**. The fixture is currently built with `-O0`, includes bring-up/initialization work, and uses correctness-first compatibility implementations. Performance work is intentionally deferred until correctness is broader.

## Build and validation targets

The AMD test path separates backend selection from architecture selection:

```bash
make BACKEND=hip GPU_ARCH=gfx900 hip-smoke
make BACKEND=hip GPU_ARCH=gfx900 runtime-test
make BACKEND=hip GPU_ARCH=gfx900 runtime-extended-test
make BACKEND=hip GPU_ARCH=gfx900 scan-test
make BACKEND=hip GPU_ARCH=gfx900 group32-test
make BACKEND=hip GPU_ARCH=gfx900 common-test
make BACKEND=hip GPU_ARCH=gfx900 host-vfs-test
make BACKEND=hip GPU_ARCH=gfx900 kernel-test
make BACKEND=hip GPU_ARCH=gfx900 preprocessor-compile-test
make BACKEND=hip GPU_ARCH=gfx900 preprocessor-fixture-test
```

The original full CUDA compiler build remains separate. A CUDA Makefile dry run has been checked during the port, but a complete CUDA hardware regression has not yet been performed on this fork.

## Port architecture

The port is deliberately introducing compatibility boundaries rather than mechanically translating the whole CUDA codebase:

```text
Original GPUCC compiler algorithms
              |
       shared source code
              |
   +----------+----------+
   |                     |
CUDA runtime/CUB      HIP runtime/rocPRIM
   |                     |
NVIDIA warp32       logical 32-lane groups
                      on AMD wave64
```

Key additions include:

- `src/gpu_runtime.cuh` — CUDA/HIP runtime abstraction;
- `src/gpu_scan.cuh` — CUB/rocPRIM scan abstraction;
- `src/gpu_group32.cuh` — logical 32-lane collective boundary;
- `src/lex_dfa.cuh` — shared lexical DFA implementation;
- shared token and portable kernel headers used by production code and focused tests.

## Known issues

Four production preprocessor kernels currently emit AMD occupancy warnings because CUDA-oriented `__launch_bounds__` targets do not map directly to gfx900 resource usage. They compile and the controlled preprocessing fixture executes correctly, so these are being treated as optimization/resource-tuning work rather than correctness blockers.

The logical 32-lane compatibility layer is also correctness-first. In particular, the current `match_any` implementation is intentionally conservative and should be optimized only after broader frontend correctness is established.

## Roadmap

Stage 3 frontend functional acceptance is complete; Stage 4 backend bring-up is next:

- [x] Prove the gfx900 HIP toolchain.
- [x] Establish a portable runtime and execute an original GPUCC kernel.
- [x] Port runtime operations, scans, DFA support, and logical 32-lane collectives.
- [x] Port the Host VFS boundary.
- [x] Compile the production GPU preprocessor for gfx900.
- [x] Execute and validate the first real preprocessing fixture.
- [x] Expand preprocessor correctness fixtures: includes, guards, nested macros, `#undef`, stringification, token pasting, comments and escapes.
- [x] Port and validate lexer/token output.
- [x] Port and validate the production structural indexer in focused fixtures.\n- [x] Integrate VFS, preprocessor, lexer and indexer; validate single- and multi-TU fixtures and repeated runs.
- [ ] Bring up Architecture D.
- [ ] Compile and run a small C program end-to-end through the HIP path.
- [ ] Run broader correctness suites and real codebases.
- [ ] Benchmark only after correctness is established.

The staged plan is in [docs/amd-gfx900-port-plan.md](docs/amd-gfx900-port-plan.md).

## Upstream project

This fork exists because of the original gpucc implementation and its GPU-native compiler architecture. The original CUDA code, architecture documentation, benchmarks, daemon design, kernel work, and compiler implementation are upstream work and remain the technical foundation of this port.

For the original CUDA architecture and results retained in this fork, see:

- [docs/architecture.md](docs/architecture.md)
- [docs/benchmarks.md](docs/benchmarks.md)
- [docs/linux-kernel.md](docs/linux-kernel.md)
- [docs/daemon.md](docs/daemon.md)

AMD-specific results in this README apply only to this port and its explicitly tested gfx900 configuration.

## Documentation

- [gfx900 port status](docs/gfx900-port-status.md) — validated milestones, tests, limitations and current frontier
- [AMD gfx900 port plan](docs/amd-gfx900-port-plan.md) — staged porting plan
- [Stage 3 preprocessor audit](docs/stage3-preprocessor-audit.md) — original CUDA dependency inventory
- [Architecture](docs/architecture.md) — original GPUCC pipeline
- [Benchmarks](docs/benchmarks.md) — original CUDA benchmark documentation

## License

[MIT](LICENSE)
