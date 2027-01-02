<p align="center">
  <img src="assets/amd-gfx900.jpeg" alt="gpucc gfx900 — AMD HIP/ROCm port" width="100%">
</p>

<p align="center">
  <strong>GPUCC port for AMD gfx900 using HIP/ROCm. Stage 4 backend and focused va_arg regressions have been validated on WX 9100-class hardware.</strong>
</p>

<p align="center">
  <a href="LICENSE"><img src="https://img.shields.io/badge/license-MIT-blue.svg" alt="MIT License"></a>
  <img src="https://img.shields.io/badge/backend-HIP%20%2F%20ROCm-orange" alt="HIP / ROCm">
  <img src="https://img.shields.io/badge/target-gfx900-red" alt="gfx900">
  <img src="https://img.shields.io/badge/status-focused%20hardware%20validation-green" alt="Focused hardware validation">
</p>

---

# gpucc-gfx900

An AMD gfx900 HIP/ROCm port of the original [GPUCC](https://github.com/kriskowal/gpucc). Its production pipeline performs preprocessing, lexing, structural indexing, declaration and signature processing, parsing to IR, x86-64 lowering, and ELF object emission on the GPU. The resulting objects are linked by the host toolchain and run on the CPU.

This is an experimental compiler port with a focused, hardware-tested C subset. It is not a claim of complete C99 or GNU C conformance.

## Supported hardware and prerequisites

The validated configuration is an AMD Instinct MI25 flashed with a Radeon Pro WX 9100 VBIOS and exposed as a WX 9100-class gfx900 device. Other boards, firmware, and ROCm versions are untested.

Build on Linux x86-64 with:

- An AMD driver and HIP/ROCm toolchain that supports `gfx900`
- `hipcc`, rocPRIM/HIP headers, GNU Make, GCC, and GNU binutils
- A working HIP runtime with access to `/dev/kfd` and the relevant `/dev/dri` device nodes

No CUDA toolkit or `nvcc` is required. The build is gfx900-only and uses Architecture D.

## Build

From the repository root:

```bash
make clean
make GPU_ARCH=gfx900
./build/gpucc-gfx900 --help
```

The compiler is `build/gpucc-gfx900`; the optional client binary is `build/gpucc-client`. The HIP compiler path defaults to `/opt/rocm/bin/hipcc` and can be overridden through the build settings in `tests/hip-compiler.mk`.

The compiler locates its bundled headers relative to its executable when possible. For a custom header directory, set `GPUCC_INCLUDE_DIR` to that directory.

## Compile and run a C program

The most portable workflow is to have GPUCC emit an object, then use the host C linker:

```bash
cat > /tmp/hello-gpucc.c <<'EOF'
int answer(void) { return 42; }
int main(void) { return answer() == 42 ? 0 : 1; }
EOF

./build/gpucc-gfx900 -c /tmp/hello-gpucc.c -o /tmp/hello-gpucc.o
cc /tmp/hello-gpucc.o -o /tmp/hello-gpucc
/tmp/hello-gpucc
```

A successful run exits with status 0. The compiler can also compile and link source inputs directly; use `-o <file>` for the resulting executable.

For multiple translation units, compile them to separate objects and link those objects with GCC:

```bash
mkdir -p /tmp/gpucc-objects
./build/gpucc-gfx900 -c --outdir /tmp/gpucc-objects src/main.c src/helper.c
cc /tmp/gpucc-objects/main.o /tmp/gpucc-objects/helper.o -o /tmp/my-program
/tmp/my-program
```

Common options:

| Option | Use |
| --- | --- |
| `-c` | Emit object file(s) without linking |
| `-o FILE` | Select executable output, or object output with `-c` |
| `--outdir DIR` | Put objects from a multi-file compile in a directory |
| `-I DIR`, `-isystem DIR` | Add a header search path |
| `-DNAME[=VALUE]` | Define a preprocessor macro |
| `-include FILE` | Force-include a header |
| `-lNAME`, `-LDIR` | Pass a library or library search path to the host linker |
| `--profile` | Print per-stage GPU pipeline timings |
| `--arch=D` | Select the supported Architecture D backend |
| `--emit-archive FILE` | Emit compiled objects into a GNU archive |

See `./build/gpucc-gfx900 --help` for the current CLI. The resident daemon options remain developer-only and are not part of the validated user workflow.

## Quick hardware smoke test

This checks the production GPU compiler path, object emission, host linking, and CPU execution:

```bash
printf 'int answer(void){return 42;}\n' > /tmp/gpucc-answer.c
./build/gpucc-gfx900 /tmp/gpucc-answer.c -c -o /tmp/gpucc-answer.o
cc tests/arch_d_integrated_harness.c /tmp/gpucc-answer.o -o /tmp/gpucc-answer-test
/tmp/gpucc-answer-test
```

Expected result: the harness reports `answer() = 42`.

## Recent changes and validation

The latest changes on `master` include:

- A `va_arg` parser fix for private-stack exhaustion. A dedicated out-of-line helper keeps the deep expression-parser recursion off the main builtin path, and the parse kernel now reserves additional private-stack headroom.
- Compile failure propagation and cleanup of partial object files, object-validation diagnostics, and rejection of unmatched translation-unit delimiters.
- Focused parser breadcrumbs, private-memory probes, and repeatable regression scripts for varargs, parser control flow, and scheduling investigations.
- A manually dispatched gfx900 GitHub Actions workflow. It requires a self-hosted runner with the gfx900 label; ordinary hosted runners cannot execute these hardware tests.

Reported physical-hardware results for the va_arg fix:

| Check | Reported result |
| --- | --- |
| Flat va_arg matrix, 5 rounds in job-debug mode | 0 faults in 20 runs |
| All constructs, 2 rounds in job-debug and main modes | 0 faults in 160 runs |
| Minimal va_arg loop regression | Exit 0 |
| Pinned while-loop discard regression | 8/8 passed |
| va_arg control-flow regression | 4/4 passed |
| Constant-return smoke test | Returned 42 |

Run the focused checks with:

```bash
ROUNDS=5 CONSTRUCTS=flat MODES=jobdebug bash tests/run-vaarg-matched-matrix.sh
ROUNDS=2 MODES="jobdebug main" bash tests/run-vaarg-matched-matrix.sh
bash tests/run-vaarg-loop-minimal.sh
bash tests/run-vaarg-loop-discard-min.sh
bash tests/run-vaarg-control-flow.sh
```

Stage 4 hardware validation also covered constant returns, arithmetic, local initialization, same-TU calls, external helper relocation, two-TU compilation and linking, and selected warp32/divergence cases. See [gfx900 port status](docs/gfx900-port-status.md) for the stage-by-stage record.

**The full `make test` target is not currently green.** The latest va_arg PR reports separate failures in `tests/c99_torture.c`, `tests/kernel_features_test.c`, and `tests/asm_torture.c` at larger parse grids. Those failures were reported as reproducing independently of the va_arg change and remain open. Do not interpret the focused va_arg results above as a pass of the full suite.

The checks above are operator-reported on one WX 9100-class gfx900 configuration. They do not establish support for every ROCm version or board, full language conformance, performance, deterministic object output, large codebases, or installed-prefix use.

## Project status and next work

Stages 1–4 established the HIP runtime, portable frontend, integrated compiler pipeline, and production Architecture D backend on the reported hardware. The targeted va_arg regression is now reported fixed. Broader language and large-grid coverage, complete release validation, packaging/install behavior, a versioned release, and performance work remain separate tasks.

The [Minimum Viable Release plan](docs/gfx900-mvr-plan.md) records the release work and validation gates. Some source-level findings in that plan predate the recent master changes; check the current code and test results before treating every historical finding as still open.

## Upstream credit and documentation

The original GPUCC compiler algorithms, architecture, CUDA implementation, and original benchmarks are upstream work. Retained CUDA files and documentation are reference material, not a supported build path or AMD performance evidence.

- [Port status](docs/gfx900-port-status.md)
- [Minimum Viable Release plan](docs/gfx900-mvr-plan.md)
- [Stage 4 host-driver audit](docs/gfx900-stage4-full-host-port-audit.md)
- [Port plan](docs/amd-gfx900-port-plan.md)
- [Original architecture](docs/architecture.md)
- [Original benchmarks](docs/benchmarks.md)
- [Original daemon design](docs/daemon.md)

## License

[MIT](LICENSE)
