# gfx900 Minimum Viable Release (MVR) Plan

**Status:** draft, pre-release. This document is the working plan to move the port from
Stage 4 functional acceptance to a tagged, installable, supportable release.

**Audience:** maintainers, and any hardware operator asked to validate a release candidate.

**Related documents:** [gfx900-port-status.md](gfx900-port-status.md) records validated
behaviour; [amd-gfx900-port-plan.md](amd-gfx900-port-plan.md) records the original staged
port plan. This document supersedes neither: it is the delivery plan for what already exists.

---

## 1. Purpose and current baseline

Stage 4 acceptance demonstrated that the production Architecture D pipeline runs end to end on
WX 9100-class gfx900 hardware and emits x86-64 ELF objects that link and execute on the host.
That establishes functional feasibility.

It does not establish that a third party can download the project, build it, install it, use
it successfully, and report a failure usefully. The distance between those two states is the
subject of this plan, and it is mostly engineering and packaging, not further porting.

The plan is deliberately conservative about claims. Where a property has not been measured it
is listed as unmeasured rather than assumed, and where a component has only stage-limited
validation it is excluded from the release rather than shipped as experimental.

---

## 2. MVR definition

### 2.1 In scope

A release that a competent Linux/ROCm user with the documented hardware can download, verify,
build, install, and use to compile small C translation units into host-linkable objects, with
documented boundaries and a reproducible validation record.

| Component | MVR treatment |
| --- | --- |
| HIP/ROCm backend, gfx900 | Supported, only backend shipped |
| Architecture D (production) | Supported |
| GPU frontend: preprocess, lex, structural index | Supported |
| GPU backend: decl pass, parse/IR, opt, x86-64 lowering, ELF emit | Supported |
| CLI (`gpucc-gfx900`) | Supported |
| `--emit-archive`, `--outdir`, multi-TU batches | Supported |
| Multi-PCH, cross-TU ICF, dead `static inline` elimination | Supported, documented as internal |
| Resident daemon (`--daemon` / `--client`) | **Not supported in this release** (see 6.4) |
| Architecture A/B/C | Rejected at CLI, as today |
| CUDA path | Not supported; reference material only |

### 2.2 Out of scope, stated explicitly in the release notes

- C++ input of any kind.
- GPU architectures other than gfx900 (gfx906, gfx908, gfx90a, gfx940+ untested and unclaimed).
- Non-Linux hosts, and any non-x86-64 host target. Output objects are x86-64 only; the compiler
  is a host-native x86-64 build and cannot cross-compile for other targets.
- Full C99/GNU-C conformance. A validated subset is claimed, listed in section 8.
- Performance claims. The production build remains `-O0` and correctness-first.
- Large codebases and daemon throughput.
- Hardening against untrusted input. The compiler is not a security boundary.

---

## 3. Release-blocking findings

The following were identified by auditing the tree against the release criteria. Each is a
blocker for a tagged release, not an enhancement. File references are to the current `master`.

| # | Finding | Evidence | Severity |
| --- | --- | --- | --- |
| B1 | No version identity | `print_usage()` and `parse_cli_opts()` in `src/main.cu` define no version flag; `tests/hip-compiler.mk` defines no version macro | High |
| B2 | Compilation failure is silent | `run_compile()` never inspects `FuncJob::error_code` after `gpu_run_backend_arch_d()`, which returns `void` | Critical |
| B3 | Installed headers are unfindable | `resolve_builtin_inc()` probes `<exe>/../include` then `<exe>/include`, else returns the literal `"include"` relative to CWD | Critical |
| B4 | Upstream attribution not preserved | `LICENSE` reads `Copyright (c) 2026 gpucc contributors`; no upstream notice despite the README declaring this a port | Critical (distribution) |
| B5 | libc header surface is unpinned | `include/` ships only 7 freestanding headers (`float.h`, `limits.h`, `stdarg.h`, `stdatomic.h`, `stdbool.h`, `stddef.h`, `stdint.h`); tests including `<stdio.h>`/`<stdlib.h>`/`<string.h>`/`<math.h>` therefore consume host libc headers | High |
| B6 | Output determinism unverified | IR/code/reloc arenas are `atomicAdd` bump allocations under work-stealing scheduling | High |
| B7 | Input-size ceilings undocumented | `MAX_SYMS_TU`, `max_deferred`, `MAX_TYPES_TU` are capped; truncation behaviour above the caps is unspecified | High |
| B8 | Minimum VRAM undocumented and unmeasured | Pool sizing branches on `vram_bytes >= 20 GB`; the working floor was never established | High |
| B9 | Runtime dependencies undocumented | Host `cc` is exec'd for linking; the assembler path needs GNU `as`; HIP build needs `cub::` (hipcub/rocprim) headers not listed anywhere | High |
| B10 | GPU device permissions undocumented | `/dev/kfd`, `/dev/dri`, `video`/`render` group membership are the most common first-run failure and appear in no document | Medium |
| B11 | No provenance bundle | Acceptance rests on operator-reported runs where "exact ROCm version and complete logs were not captured" | High |
| B12 | Repository hygiene | `.agsync/config.json` is an unrelated tool artifact; `src/arch_abc.cu` and the CUDA-era `docs/benchmarks.md` can be misread as supported paths | Medium |
| B13 | No CI, templates or contributing guidance | No `.github/` directory at all | Medium |
| B14 | Stale documentation drift | README Stage 4 record and `LICENSE` both carry year 2026; reconcile before tagging | Medium |

---

## 4. Phase 0 — code blockers

These are source changes. They gate the release and cannot be discharged by documentation.

### 4.1 Version identity (B1)

- Add `GPUCC_VERSION` to `tests/hip-compiler.mk` as `-DGPUCC_VERSION=\"<semver>\"`, defaulting to
  `0.1.0-dev` so local builds are distinguishable from release builds.
- Add `--version` to `parse_cli_opts()`, printing `gpucc-gfx900 <version> (HIP/ROCm, gfx900,
  Architecture D)` and exiting 0. Include the build-time ROCm/HIPCC path and `-O` level, since
  the first question in every bug report is "which build".
- Add `--version` to the `--help` text and to the usage footer.

### 4.2 Error propagation and exit contract (B2)

This is the most important item in the plan. A compiler that emits a silently incomplete object
is worse than one that refuses, because the failure resurfaces as an unexplained link error or,
at `-O0` with coincidental layout, as incorrect code.

- Have `gpu_run_backend_arch_d()` return a status, or populate an error count in
  `CompiledObjResult`, aggregated from `FuncJob::error_code` per TU.
- In `run_compile()`, after the backend returns, check the aggregate. If any TU failed:
  - print a diagnostic naming the source file and, where available, the failing symbol;
  - do not write that TU's object, or write nothing at all for a `-c` single-TU invocation;
  - return nonzero.
- Define and document the exit codes: `0` success, `1` compilation failure, `2` usage error,
  `127` unsupported architecture (preserving current Architecture A rejection behaviour).
- Route diagnostics to stderr; keep stdout for `--profile` output only.

**Exit criterion:** a fixture using a deliberately unsupported construct exits nonzero with a
named diagnostic instead of producing an object.

### 4.3 Install and builtin include resolution (B3)

Current behaviour makes any installed binary rely on being run from a directory containing
`include/`. Fix in one of two ways, and record the decision:

1. **Preferred:** install the 7 headers to `$(PREFIX)/include/gpucc-gfx900/` and teach
   `resolve_builtin_inc()` to probe that path relative to `/proc/self/exe`, with
   `GPUCC_INCLUDE_DIR` as the documented override.
2. Install headers flat into `$(PREFIX)/include/` and rely on the existing `../include` probe.
   This is simpler but pollutes the prefix and conflicts with system headers.

Also required:

- `install` and `uninstall` targets honouring `PREFIX` and `DESTDIR`.
- `install` must install `LICENSE` and `NOTICE` (see B4) alongside the binaries.
- Add a post-install self-check documented in `INSTALL.md`: build and run the smoke test from a
  directory that contains no `include/`.

### 4.4 Diagnostic self-test (support triage)

Add `--diagnose`, which reports and exits:

- device count, name, gcnArchName, total VRAM, free VRAM;
- ROCm/HIP build version and the resolved `HIPCC` path;
- `/dev/kfd` and `/dev/dri` presence and effective group membership;
- a built-in in-process compile of a constant-return TU through the full GPU pipeline, with
  pass/fail and elapsed time.

Rationale: acceptance for this port is single-operator and partly unlogged, so every inbound
report needs a uniform, copy-pasteable environment record. This is small and pays for itself
immediately.

### 4.5 Build flags

- Make `HIPFLAGS` and `HIPDEFS` genuinely overridable from the command line rather than only
  assignable in the makefile.
- Ensure a release build is reproducible from a clean checkout with only `make GPU_ARCH=gfx900`.

---

## 5. Phase 1 — legal, reproducibility, hygiene

### 5.1 Attribution (B4)

- Add a `NOTICE` file reproducing the upstream copyright and permission notice verbatim, with
  the upstream project URL as cited in the README. Verify the cited upstream repository and
  license text are correct before publishing; do not rely on the README link alone.
- Amend `LICENSE` to carry both the upstream notice and `Copyright (c) <year> gpucc-gfx900
  contributors`. MIT requires the upstream notice be retained in redistributions.
- Confirm which files are derived from upstream versus new work, and state it in `NOTICE`.
  `src/arch_abc.cu`, `src/gpu_preprocess.cuh`, `src/gpu_func_codegen.cuh` and the CUDA-era docs
  are the likely derived set on inspection; confirm rather than infer.

### 5.2 Toolchain pinning (B5, B9)

Because the compiler consumes host libc headers, the host distribution is part of the
reproducibility surface, not incidental.

- Pin in the build container: ROCm version, `gcc` version, base image digest, and therefore
  glibc and header versions.
- Enumerate the actual ROCm header dependencies by building clean and recording what is
  required — including the HIP `cub::` shim headers behind `DeviceRadixSort`, `DeviceScan` and
  `DeviceReduce`, which the current dependency list does not mention.
- Document the validated matrix as exactly that: one distribution release, one ROCm version.
  Everything else is "untested", not "compatible".

### 5.3 Repository hygiene (B12)

- Remove `.agsync/` or add it to `.gitignore` with a note; it is unrelated to the port.
- Move CUDA-era reference material that implies a supported path — `src/arch_abc.cu`,
  `docs/benchmarks.md` — under an explicitly labelled reference location, or annotate each file
  header as non-buildable reference material.
- Reconcile the dated records (B14) so the release is internally consistent.
- Reconcile against the existing `port/gfx900-stage5` branch before tagging: either fold it in
  or leave it out of the release scope deliberately, and say which.

### 5.4 Determinism (B6)

Add a gate that compiles the same input twice and byte-compares the objects. Two outcomes are
acceptable, one is not:

- identical output: claim determinism, gate on it;
- differing output: document the fact prominently, because users will diff objects and conclude
  the compiler is corrupting data.

Do not leave this unmeasured.

### 5.5 Limits measurement (B7, B8)

Measure and publish, on the reference hardware:

- largest single TU (token count) that compiles correctly, and what happens past the
  `MAX_SYMS_TU` / `max_deferred` caps — refusal or truncation;
- smallest VRAM configuration that completes a compile, and behaviour when VRAM is insufficient
  (clean error versus HIP failure mid-pipeline);
- largest practical multi-TU batch, and whether `--batch-size` needs adjusting below
  `MAX_JOBS_TU`.

Publish as a "validated limits" table with the hardware and ROCm version it was measured on.

---

## 6. Phase 2 — documentation and support surface

### 6.1 Required documents

| Document | Content |
| --- | --- |
| `INSTALL.md` | Prerequisites, device permissions, build, install, post-install verification, uninstall |
| `docs/supported-hardware.md` | Validated board/VBIOS/ROCm/kernel combination; everything else marked untested |
| `docs/known-limitations.md` | Language subset, size limits, VRAM floor, `-O0`, occupancy warnings, absent daemon support |
| `docs/cli-reference.md` | Every flag, exit codes, stderr/stdout discipline |
| `docs/env-vars.md` | Every `GPUCC_*` variable, including which are debug-only |
| `docs/troubleshooting.md` | No device found, permission denied, occupancy warnings, link errors from incomplete objects |
| `CONTRIBUTING.md`, `SECURITY.md`, issue templates | Issue template must require `--diagnose` output |

### 6.2 Environment variable reference

The tree currently reads at least the following, none of it documented:
`GPUCC_INCLUDE_DIR`, `GPUCC_TRACE`, `GPUCC_PROFILE` (does not exist — say so or add it),
`GPUCC_NO_PCH`, `GPUCC_MAX_PCHS`, `GPUCC_NO_COMP_PCH`, `GPUCC_KEEP_ASM`,
`GPUCC_NO_INPROC_ASM`, `GPUCC_NO_TAIL_SCHED`, `GPUCC_DISK_THREADS`, `GPUCC_PARSE_CARVEOUT`,
`GPUCC_PARSE_WPS`, `GPUCC_PARSE_LPW`, `GPUCC_NO_PAR_SPLIT`, `GPUCC_NO_ICF`,
`GPUCC_ENABLE_LEAN`, `GPUCC_DUAL_LEAN`, `GPUCC_LEAN_LPW`, `GPUCC_DUAL_LEAN_TOKS`,
`GPUCC_DUAL_LEAN_WPS`, `GPUCC_SOLO_SMS`, `GPUCC_SOLO_DRAIN`, `GPUCC_CLEAN_EXIT`,
`GPUCC_DAEMON`, `GPUCC_DAEMON_SOCK`, `GPUCC_DAEMON_DEBUG`.

Several of these are the only available workaround for a mis-tuned launch configuration, so
documenting them is user-visible functionality, not internals trivia.

### 6.3 Provenance bundle (B11)

Attach to the release a single validation record containing:

- `uname -a`, distribution release, `gcc --version`, glibc version;
- `hipcc --version`, ROCm package versions, `rocminfo` device section;
- board identity, VBIOS, and confirmation that the WX 9100 flash is in use;
- full transcript of the validation gates in section 8, including the determinism and
  failure-path gates;
- the compiler binary's `--version` and `--diagnose` output.

State plainly in the release notes that validation is single-operator on one board pair, and
link the bundle. This converts an unverifiable claim into a reproducible record, which is the
only responsible way to publish a release that cannot be independently re-run in CI.

### 6.4 Daemon status

The resident daemon is Stage 3-validated only, `chdir()`s globally per request, retains GPU
state between requests, and listens on a uid-derived, guessable `/tmp` path with no
authentication. Shipping it as "experimental" invites use of the least-tested, highest-blast-radius
component.

Decision for this release: **document it as not supported**, omit it from `INSTALL.md` and the
CLI quick reference beyond a single line in `known-limitations.md`, and keep the flags present
for developer use. Re-admit it to the supported surface only after Stage 4 daemon validation
with concurrent clients and a sender-credential check.

---

## 7. Phase 3 — tag and publish

### 7.1 Artifacts

| Artifact | Production |
| --- | --- |
| `gpucc-gfx900-<ver>-src.tar.gz` | `git archive` of the tag |
| `gpucc-gfx900-<ver>-bin.tar.gz` | Built in the pinned container; must include `build/gpucc-gfx900`, `build/gpucc-client`, `include/`, `tests/`, `LICENSE`, `NOTICE` |
| `validation-report.txt` | Per 6.3 |
| `SHA256SUMS` | Over all of the above |
| Detached signature | Optional but preferred |

Note: any binary tarball must ship `tests/`, because the documented smoke test uses
`tests/arch_d_integrated_harness.c`. Shipping a tarball with instructions that reference absent
files has already been a defect in earlier drafts of this plan.

### 7.2 Release notes skeleton

1. What this is, and the exact validated hardware/ROCm combination.
2. What is supported, linking the known-limitations document.
3. Install in four commands.
4. Verification: expected output of `--version`, `--diagnose`, and the smoke test.
5. Provenance bundle link.
6. Explicit "not supported" list, ordering daemon, non-gfx900 archs and C++ first.
7. Attribution to upstream.
8. How to report an issue, requiring `--diagnose` output.

---

## 8. Release validation gates

`make release-test` must exercise, on physical validated hardware:

| Gate | Description |
| --- | --- |
| G1 | Clean build from a pristine checkout in the pinned container |
| G2 | `--help` and `--version` succeed and are self-consistent |
| G3 | `--diagnose` reports the expected device and passes its self-test |
| G4 | Smoke: constant-return TU compiles, links via `cc`, and returns 42 |
| G5 | Arithmetic, local initialisation, and same-TU calls return 42 via the host harness |
| G6 | External helper relocation plus host linking |
| G7 | Two-TU production compile and link |
| G8 | C99 torture fixture passes |
| G9 | Kernel features fixture passes |
| G10 | Inline asm torture fixture passes |
| G11 | `tests/arch-d-reloc.mk` link test passes |
| G12 | Determinism: repeated compile of a fixed input yields identical objects (or the deviation is documented) |
| G13 | Failure path: unsupported construct exits nonzero with a named diagnostic and emits no object |
| G14 | Installed-binary test: all of the above from a directory containing no `include/` |
| G15 | Ten consecutive runs of the smoke and torture gates, no HIP errors, hangs or resets |

G12, G13 and G14 are new relative to the Stage 4 record and are the ones most likely to fail
first. Schedule them early.

---

## 9. Release checklist

**Code**
- [ ] `GPUCC_VERSION`, `--version`, version in `--help`
- [ ] Backend error aggregation; nonzero exit; documented exit codes
- [ ] `resolve_builtin_inc()` / install-path fix; `install`/`uninstall` targets
- [ ] `--diagnose`
- [ ] `release-test` target implementing G1–G15

**Legal and reproducibility**
- [ ] `NOTICE` with verified upstream notice; `LICENSE` amended
- [ ] Pinned container build; ROCm/gcc/glibc pinned and documented
- [ ] Full header dependency list including HIP `cub::` shim packages
- [ ] `.agsync/` removed; CUDA-era material quarantined or annotated
- [ ] Dates reconciled across README, `LICENSE` and status documents
- [ ] `port/gfx900-stage5` reconciled and its status stated

**Measurement**
- [ ] Determinism result recorded
- [ ] Validated size and VRAM limits measured and published
- [ ] One cold and one warm compile time for a fixed input recorded (guardrail, not a benchmark claim)

**Documents**
- [ ] `INSTALL.md`, supported hardware, known limitations, CLI reference, env vars, troubleshooting
- [ ] `CONTRIBUTING.md`, `SECURITY.md`, issue templates requiring `--diagnose`
- [ ] Daemon documented as unsupported

**Publication**
- [ ] Validation report bundle produced
- [ ] Source and binary tarballs built, `tests/` included
- [ ] `SHA256SUMS` generated; optional detached signature
- [ ] Annotated tag pushed; GitHub release with the section 7.2 structure
- [ ] Tag verified to build clean from a fresh clone of the tag

---

## 10. Risks

| Risk | Assessment | Response |
| --- | --- | --- |
| Single-operator, single-board validation | Cannot be mitigated by CI in this release | Publish the provenance bundle and state the limitation; add a self-hosted CI runner post-release |
| Host libc header dependency | Glibc/gcc drift silently changes what compiles | Pin the container, publish the matrix, ship a self-contained libc subset in a later release |
| Silent incomplete objects if B2 slips | Would produce unexplained misbehaviour in user code | Treat B2 as the release's hard gate; no tag without G13 passing |
| Users expect other gfx targets or CUDA | Reputation and support load | "gfx900 only" in the first line of the README and release notes |
| ROCm drift on user machines | Unsupported ROCm versions fail obscurely | `--diagnose` reports the version; `troubleshooting.md` lists tested versions |
| Performance expectations | `-O0` is slow and occupancy warnings persist | Publish one timing as a guardrail; state no optimisation work has been done |
| Scope creep from `port/gfx900-stage5` | Release slips | Stage 5 work is explicitly post-MVR; tag from a release branch cut off `master` |

---

## 11. Deferred to post-MVR

Ordered by value to users, not by implementation convenience:

1. Self-hosted gfx900 CI runner executing G1–G15 on tag.
2. Self-contained libc header subset, removing the host-header dependency (B5).
3. Optimization or at minimum occupancy tuning for the four known warning kernels
   (`k_vfs_fold_tmpl_ifs`, `k_pp_skeleton_fast`, `k_pp_skeleton`, `k_pp_expand_misses`).
4. Daemon re-admission: concurrent clients, per-request cwd isolation, sender credential check,
   Stage 4 validation.
5. Broader C99/GNU-C conformance with a published pass/fail matrix.
6. First real codebase target (a small, self-testing C project) as an integration milestone.
7. Reproducible-build guarantee for the compiler binary itself.
8. Packaging (deb/rpm) and a distribution-agnostic container image.
9. Additional architectures — a separate porting effort, not a release increment.

---

## 12. Open questions requiring hardware access

These cannot be resolved by reading the source and should be answered on the reference board
before Phase 3:

1. What is the smallest VRAM configuration that completes a compile, and does insufficient VRAM
   fail cleanly or as an opaque HIP error?
2. Is emitted output byte-identical across runs, and across `--batch-size` values?
3. At what token count does a single TU begin to truncate or fail, and is the failure loud?
4. Does a native WX 9100 (unflashed) behave identically? Currently untested and therefore
   should not be claimed either way.
5. What is the cold and warm compile time for a fixed, publishable input?
6. Does the installed-binary path work today, or does every invocation depend on CWD? (B3
   predicts it fails; confirm before and after the fix.)
