<p align="center">
  <img src="assets/amd-gfx900.jpeg" alt="gpucc gfx900 — AMD HIP/ROCm port" width="100%">
</p>

<p align="center">
  <strong>AMD gfx900 / HIP port of gpucc — production Architecture D bring-up validated on WX 9100.</strong>
</p>

<p align="center">
  <a href="LICENSE"><img src="https://img.shields.io/badge/license-MIT-blue.svg" alt="MIT License"></a>
  <img src="https://img.shields.io/badge/backend-HIP%20%2F%20ROCm-orange" alt="HIP / ROCm">
  <img src="https://img.shields.io/badge/target-gfx900-red" alt="gfx900">
  <img src="https://img.shields.io/badge/status-stage%204%20validated-green" alt="Stage 4 validated">
</p>

---

# gpucc-gfx900

An AMD gfx900-only HIP/ROCm port of the original [gpucc](https://github.com/kriskowal/gpucc) project, preserving its GPU-native C compiler architecture. The production pipeline runs GPU preprocessing, lexing, structural indexing, declarations, deferred signatures, parsing/IR, x86-64 lowering and ELF emission, followed by host linking and CPU execution.

## Tested hardware

AMD Instinct MI25 boards flashed with Radeon Pro WX 9100 VBIOS, exposed as WX 9100-class gfx900 devices. Other firmware, GPU and ROCm configurations are not certified.

## Build

Use Linux on an x86-64 host, a working AMD driver and HIP/ROCm toolchain that supports gfx900, rocPRIM headers, GNU Make, GCC and binutils. Check that the runtime enumerates the GPU and hipcc accepts gfx900. No CUDA toolkit or nvcc is required.

```bash
make clean
make GPU_ARCH=gfx900
./build/gpucc-gfx900 --help
```

The default compiler is build/gpucc-gfx900; the client is build/gpucc-client. Architecture D is the only supported backend. HIPCC can override the default /opt/rocm/bin/hipcc path.

## End-to-end smoke test

```bash
printf 'int answer(void){return 42;}\n' > /tmp/gpucc-answer.c
./build/gpucc-gfx900 /tmp/gpucc-answer.c -c -o /tmp/gpucc-answer.o
cc tests/arch_d_integrated_harness.c /tmp/gpucc-answer.o -o /tmp/gpucc-answer-test
/tmp/gpucc-answer-test
```

Expected: Integrated GPUCC gfx900 answer() = 42.

## Validation

```bash
make hip-smoke runtime-test runtime-extended-test kernel-test scan-test group32-test common-test host-vfs-test sort-test block-test
make preprocessor-compile-test preprocessor-fixture-test preprocessor-include-fixture-test preprocessor-lexical-fixture-test preprocessor-multitu-fixture-test lexer-compile-test lexer-fixture-test indexer-compile-test indexer-fixture-test frontend-fixture-test frontend-multitu-fixture-test
make arch-d-warp32-extended-test arch-d-warp32-divergence-test
make -f tests/arch-d-reloc.mk arch-d-reloc-link-test
```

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

## Roadmap

Stages 1–4 established the toolchain, runtime, integrated frontend and production backend as functionally accepted. That gate is not the same as a shippable release, and the gap is now tracked explicitly rather than implied.

The active delivery path is **[docs/gfx900-mvr-plan.md](docs/gfx900-mvr-plan.md)**, the Minimum Viable Release plan. It records the fourteen release blockers found by auditing the tree against release criteria — including missing version identity, silently incomplete objects when a function fails, installed binaries that cannot resolve their builtin headers, and unpreserved upstream attribution — together with the pinned toolchain and libc header surface, the measured size and VRAM limits, the documentation set, and the fifteen release validation gates.

Stage 5 work — broader language conformance, real-codebase integration, daemon re-validation, and occupancy and performance tuning — follows the MVR and is deliberately outside the 0.1 scope.

## Upstream credit and documentation

The original GPUCC compiler algorithms, architecture, CUDA implementation and original benchmarks are upstream work. Retained CUDA source and documentation are reference material, not a supported build path or AMD performance evidence.

- [Minimum viable release plan](docs/gfx900-mvr-plan.md)
- [Port status](docs/gfx900-port-status.md)
- [Stage 4 host-driver audit](docs/gfx900-stage4-full-host-port-audit.md)
- [Port plan](docs/amd-gfx900-port-plan.md)
- [Original architecture](docs/architecture.md)
- [Original benchmarks](docs/benchmarks.md)
- [Original daemon design](docs/daemon.md)

## License

[MIT](LICENSE)
