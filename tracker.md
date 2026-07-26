# Nexora Labs — Project Tracker

> **Last Updated**: 2026-07-26
> **Current Phase**: Phase 3 — **In Progress** (1 of 5 components done)
> **Gates**: 194/194 tests · **100% coverage** · 0 type errors (strict) · 0 lint errors · toolchain 17/17 · CI green
> **HEAD**: `6c5de9f`, pushed, `main` in sync with `origin/main`
> **Project**: Edge AI Compiler Stack for RISC-V targets

> [!IMPORTANT]
> **Next session starts here**: add an `offset` operand to the 9 RVV memory
> ops. A GEMM kernel cannot be expressed without it — see
> [Phase 3 Progress](#phase-3-progress--2026-07-26) below. Everything else in
> Phase 3 is blocked on this.

---

## Project Overview

Nexora is an MLIR/xDSL-based compiler stack that lowers PyTorch/ONNX neural networks into optimized C code with RISC-V Vector (RVV) intrinsics for edge AI inference. Think "CUDA for the RISC-V edge."

**Product Suite**: Compiler → Runtime → SDK → Performance Analyzer

---

## Key Decisions Made

| Decision | Answer | Date |
|:---|:---|:---|
| NN architectures | All (CNNs, YOLO, Transformers) in phased approach | 2026-07-21 |
| RISC-V dev board | Will decide in Phase 4 | 2026-07-21 |
| Precision targets | Tackle quantization (INT8/FP16) from the beginning | 2026-07-21 |
| Gemmini array dimensions | 16×16 PE mesh (scalable to 32×32 in NPU phase) | 2026-07-21 |
| Licensing model | Source-available with dual license — **not yet reflected in code**, see Open Items | 2026-07-21 |
| Primary RISC-V C compiler | **Clang 20** (GCC 13.2 as cross-check) — Ubuntu 24.04 has no GCC 14, and FP16/`zvfh` needs it | 2026-07-25 |
| LLVM version | Pinned to major **20** — emitc→C output is not stable across majors | 2026-07-25 |
| **Strategic differentiator** | **Certified compilation** — evidence bundles (parametric WCET, error bounds, traceability), *not* raw throughput. See plan v2 §2–3 | 2026-07-25 |
| **Anchor vertical** | Both, sequenced: generic evidence layer → sonar CNN validation (NIO/Goa) → CEMILAC artefacts | 2026-07-25 |
| **Licensing (resolved)** | **Open-core.** Dialects/codegen/runtime stay MIT (already public, and commoditized anyway); the evidence engine is commercial and lives in a separate repo | 2026-07-25 |

---

## Phase Status

Numbering follows **plan v2** (`implementation_plan.md` §5). The v1 numbering
in earlier revisions of this file is obsolete — v2 reorders around the
certified-compilation differentiator.

| Phase | Description | Status | Notes |
|:---|:---|:---|:---|
| **Phase 1** | Environment & Foundation | ✅ Complete | Installable package, CI, toolchain scripts, `setup_wsl.md` |
| **Phase 2** | Custom RVV + Gemmini Dialects | ✅ Complete | 24 RVV ops, 10 Gemmini ops, full round-trip coverage |
| **Phase 3** | Micro-kernel generator + provenance | 🔨 **In Progress** | 1/5 components done — see below |
| Phase 4 | Evidence layer v1 (traceability + memory cert) | ⬜ Not Started | *Milestone A* |
| Phase 5 | **Parametric WCET engine** ⭐ | ⬜ Not Started | *Milestone A* — the differentiator. Needs boards |
| Phase 6 | Model frontend (torch-mlir / ONNX) | ⬜ Not Started | *Milestone B* |
| Phase 7 | Quantization + error-bound engine ⭐ | ⬜ Not Started | *Milestone B* — needs INT32 accumulation chain first |
| Phase 8 | Graph optimization + runtime | ⬜ Not Started | *Milestone B* |
| Phase 9 | SDK, target profiles, Analyzer | ⬜ Not Started | *Milestone C* |
| Phase 10 | E2E pipeline + benchmark suite | ⬜ Not Started | *Milestone C* |
| Phase 11 | Certification dossier pilot | ⬜ Not Started | *Milestone C* — sonar CNN, then CEMILAC |
| Phase 12 | FPGA prototyping / Gemmini | ⬜ Not Started | Long-term |
| Phase 13 | Custom NPU / ASIC | ⬜ Not Started | Long-term |

---

## Quality Gates

All three must pass before any phase is marked complete. Run from `nexora-compiler/`:

```powershell
.\.venv\Scripts\python.exe -m pytest --cov=nexora   # 194 passed, 100% coverage
.\.venv\Scripts\python.exe -m pyright               # 0 errors, 0 warnings
.\.venv\Scripts\python.exe -m ruff check .          # All checks passed!
```

Coverage is 100% on `nexora/` and is expected to stay there. It is not
vanity: the last defect found (#8 below) was in a validation branch that
nothing exercised, and it was invisible until coverage pointed at the line.
`pyright` also passes in **strict** mode, not only the configured `basic`.

CI ([`.github/workflows/ci.yml`](.github/workflows/ci.yml)) enforces all three on Ubuntu + Windows × Python 3.10 + 3.13, plus a wheel-contents check and shellcheck.

---

## What's Built — File Inventory

### Phase 1 — Foundation

| File | Purpose | Quality |
|:---|:---|:---|
| `nexora-compiler/pyproject.toml` | Build config, hatch wheel packaging, pytest/pyright/ruff config | ✅ Production |
| `nexora-compiler/nexora/py.typed` | PEP 561 marker so consumers see our type hints | ✅ Production |
| `nexora-compiler/scripts/setup_wsl_toolchain.sh` | Idempotent Linux toolchain installer | ✅ Production |
| `nexora-compiler/scripts/verify_toolchain.sh` | Cross-compiles + runs RVV kernels under QEMU at VLEN 128/256 | ✅ Production |
| `setup_wsl.md` | Environment documentation (both OSes, troubleshooting) | ✅ Production |
| `.gitattributes` | Enforces LF for `*.sh` — autocrlf would corrupt them | ✅ Production |
| `.github/workflows/ci.yml` | Tests, types, lint, wheel verification, shellcheck | ✅ Production |

### Phase 2 — Dialects (CORE IP)

| File | Purpose | Quality |
|:---|:---|:---|
| `nexora/dialects/rvv.py` | RVV dialect — **24 ops, 8 types**, SEW/LMUL legality model | ✅ Production |
| `nexora/dialects/gemmini.py` | Gemmini systolic array — 10 ops, 3 address types, `GemminiHWConfig` | ✅ Production |
| `tests/test_rvv_dialect.py` | RVV unit + negative + pipeline tests (**65**) | ✅ Production |
| `tests/test_gemmini_dialect.py` | Gemmini unit + negative + E2E sequence tests (**61**) | ✅ Production |
| `tests/test_ir_roundtrip.py` | **42 tests** — every op print→parse→print, with coverage enforcement | ✅ Production |

### Phase 3 — In progress (CORE IP)

| File | Purpose | Status |
|:---|:---|:---|
| `nexora/ir/provenance.py` | Stable IDs + semantic roles; completeness/uniqueness/determinism auditing | ✅ Done (`6c5de9f`) |
| `tests/test_provenance.py` | **26 tests** | ✅ Done |
| `docs/superpowers/specs/2026-07-26-phase3-microkernel-provenance-design.md` | Design spec + the findings that forced it | ✅ Done (`554bd8c`) |
| `nexora/generators/microkernel.py` | `KernelSpec` → traced IR | ⛔ **Blocked** — see below |
| `nexora/transforms/rvv_to_emitc.py` | RVV → `emitc.call_opaque` | ⬜ Not started |
| `nexora/emit/c_emitter.py` | Lowered IR → C, recording line numbers | ⬜ Not started |
| `nexora/emit/line_map.py` | `nexora.id → C line` traceability artefact | ⬜ Not started |

---

## Phase 3 Progress — 2026-07-26

### ⛔ BLOCKER: RVV memory ops have no `offset` operand

**This is where the next session starts.** A GEMM kernel needs to load from a
computed address that changes every iteration:

```c
vfloat32m1_t a = __riscv_vle32_v_f32m1(A + p * m + i, vl);
/*                                        ^^^^^^^^^^ dynamic */
```

Our ops take only a base memref and `vl`, so they can only address offset zero:

```python
class Vle32F32M1Op(IRDLOperation):
    base = operand_def(MemRefType[f32])   # start of buffer only
    vl   = operand_def(IndexType)
```

A GEMM micro-kernel is therefore **impossible to express today**. The v1 plan
sketch had `offset = operand_def(IndexType)` and it was dropped during Phase 2
implementation; nothing caught it because no test ever built a real kernel.

**Fix**: add an `offset: IndexType` operand to the 9 load/store ops —
`vle32_f32m1`, `vlse32_f32m1`, `vse32_f32m1`, `vle16_f16m1`, `vse16_f16m1`,
`vle8_i8m1`, `vse8_i8m1`, `vle32_i32m1`, `vse32_i32m1`. This matches MLIR's own
`vector.load %base[%i]` and maps cleanly to `A + off` in emitted C. Update
their unit tests and the round-trip cases in `test_ir_roundtrip.py`
(the coverage test there will fail until every op is handled, which is the
point).

### Design decisions made (spec has full rationale)

| Decision | Choice | Why |
|:---|:---|:---|
| C emission | **We own the emitter** | `mlir-translate` cannot produce op→C-line mapping, and that mapping *is* the product. Bonus: removes the WSL round-trip, so the pipeline is Windows-native |
| Tile height | `m_vregs × VLMAX`, **not** a fixed element count | A fixed count wastes half the vector unit on one board. Also *why the WCET claim works* — `m_vregs` is compile-time, so `ceil(m/(m_vregs·VLMAX))` is symbolic |
| Strip-mine loop | `scf.while` + provenance attributes | `scf.for`'s step must be loop-invariant; ours is the runtime `vl`. Rejected a custom op to keep IR standard |
| Provenance carrier | Flat `nexora.id` + `nexora.role` attributes | xDSL has no `Location`. Flat keeps printed IR readable — the IR is itself a certification artefact |

### Findings from exploration (verified, not assumed)

Each of these would have cost a week if found mid-implementation:

1. **xDSL has no `Location` support.** `Operation` has no `.location`; there is
   no `loc()` mechanism. Provenance must ride on discardable attributes.
2. **MLIR conversion passes discard discardable attributes.** Verified
   directly: `nexora.loop_id` on an `scf.for` vanished under
   `--convert-scf-to-emitc`, and that op was *converted*, not dead-coded.
3. **MLIR 20 does provide** `--convert-{scf,arith,memref,func}-to-emitc`.
   Tempting free lowering, ruled out by finding 2 for anything traced.
4. **`mlir-translate --mlir-to-cpp` emits no location info** and renames every
   value to `v1, v2, v3`.

Findings 2 and 4 together mean the MLIR text pipeline **structurally cannot**
produce the op→C-line artefact DO-178C Level A wants. That is the entire basis
for owning the C emitter.

`mlir-translate` is retained as a **differential test oracle**: lower the same
kernel both ways, compile both, assert identical numerics.

### Session order for next time

1. `offset` operands on the 9 memory ops (unblocks everything)
2. `nexora/generators/microkernel.py` — f32, `m_vregs=1`, parametric `nr`
3. `nexora/transforms/rvv_to_emitc.py`
4. `nexora/emit/c_emitter.py` + `line_map.py`
5. QEMU numerical validation at VLEN 128 **and** 256, plus the differential oracle

---

### RVV op inventory (24)

| Group | Count | Ops |
|:---|:---|:---|
| Configuration | 1 | `vsetvli` |
| FP32 | 9 | `vle32`, `vlse32`, `vse32`, `vfmacc.vf`, `vfmv.v.f`, `vfadd.vv`, `vfmul.vf`, `vfmax.vf`, `vfmin.vf` |
| FP16 | 5 | `vle16`, `vse16`, `vfmacc.vf`, `vfmv.v.f`, `vfwcvt.f.f` |
| INT8 | 3 | `vle8`, `vse8`, `vmv.v.x` |
| Widening/narrowing | 3 | `vmv.v.x.i16m2`, `vwmacc.vx.i16m2`, `vnclip.wx.i8m1` |
| INT32 | 3 | `vle32.i32m1`, `vse32.i32m1`, `vmv.v.x.i32m1` |

---

## Defects Found and Fixed (2026-07-25 hardening pass)

The previous tracker recorded "93/93 tests passing", and that was **accurate
for the last commit** (`eb46df5`) — verified by re-running the suite at that
commit. The gap was that the working tree had drifted ahead of it: an
unfinished type-hardening pass, uncommitted, had taken the suite to 104 tests
with 1 failing and carried three latent defects in with it.

Investigating that one failure surfaced eight defects in total. Three of them
were invisible to the test suite as it stood — two because no test exercised
the code path, and one because `verify()` structurally cannot detect
malformed IR that only a parser would reject.

The lesson worth keeping: the tracker was not lying, it was measuring a
different tree than the one being worked in. Status is only meaningful when
it names the commit it describes.

| # | Defect | Root cause | Impact if shipped |
|:--|:---|:---|:---|
| 1 | `test_quantized_int8_gemm_pattern` failing | Incomplete type-hardening pass left an `IndexType()` where `Vse8I8M1Op` requires `memref<?xi8>` | Red suite |
| 2 | **Package was never installable** | `pyproject.toml` lacked `[tool.hatch.build.targets.wheel]`; dist name `nexora-compiler` ≠ package dir `nexora`, so hatchling's heuristic hard-failed | Documented install command failed; imports only worked via pytest's `sys.path` injection |
| 3 | **All RVV memref IR was unparseable** | `MemRefType(ty, [-1])` prints `memref<-1xf32>`; MLIR spells a dynamic dim `?` = `DYNAMIC_INDEX` (INT64_MIN). `verify()` cannot detect this — only a parse can | Would have blocked Phase 3 entirely: no `.mlir` files, no `mlir-opt` interop, no file-based tests |
| 4 | Signature-variance violation ×11 | Hand-written `parse_parameters(cls, parser: Parser)` narrowed the base's `AttrParser` parameter. All 22 overrides were redundant — the base already handles zero-parameter attributes | Type errors; 22 lines of misleading boilerplate |
| 5 | Illegal SEW/LMUL accepted | No check that SEW/LMUL ≤ ELEN. `e64mf8` verified cleanly but `__riscv_vsetvl_e64mf8` does not exist | Compiler would emit C that fails to build |
| 6 | No way to init an INT16 accumulator | `vwmacc` accumulates into an existing `vint16m2_t` with no op to materialise a zeroed one | Quantized pipeline had no legal entry point; the test faked it with four disconnected blocks |
| 7 | Overclaimed INT32 accumulation | Docstrings described an INT32 accumulation path with no ops implementing it | Silent numerical overflow on long-k layers |
| 8 | `max_tiles_in_spad(tile_dim=0)` returned 256 | `td = tile_dim or self.dim` — `0` is falsy, so an explicit zero silently fell back to the default dimension. The `<= 0` guard was only reachable via a *negative* value | Tiling optimizer would get a plausible-looking count for an invalid candidate instead of an error |

---

## Toolchain — Verified 2026-07-25

`bash nexora-compiler/scripts/verify_toolchain.sh` → **17 passed, 0 failed, 1 documented warning.**
`IR → emitc → C → riscv64 → QEMU` is proven end to end.

| Precision | Clang 20 | GCC 13 | QEMU 8.2.2 execution |
|:---|:---:|:---:|:---|
| FP32 | ✅ | ✅ | ✅ VLEN 128 (`vl=4`) + 256 (`vl=8`) |
| INT8 | ✅ | ✅ | ✅ VLEN 128 (`vl=16`) + 256 (`vl=32`) |
| FP16 | ✅ compile | ❌ no `vfloat16m1_t` | ⚠️ not executable — QEMU lacks `zvfh` |

### Findings that constrain Phase 3

These came out of running real kernels rather than reading docs, and each is
a design input for the micro-kernel generator and the RVV→EmitC pass:

1. **Kernels must strip-mine.** `vsetvl` returns `min(avl, VLMAX)`, not the
   requested length. A kernel assuming one vector covers the array passes at
   VLEN=256 and silently corrupts at VLEN=128. The generator must emit
   `for (i = 0; i < n; i += vl) { vl = vsetvl(n - i); ... }`.
2. **`vnclip` has two incompatible signatures.** Clang 20 takes an explicit
   `vxrm` (RVV 1.0 form); GCC 13 takes three arguments and reads the CSR, and
   does not declare `__RISCV_VXRM_RNU`. No single source form compiles on
   both, so the lowering pass must branch on target compiler when emitting
   `VnclipWxI8M1Op`'s `rounding_mode` property.
3. **FP16 numerics are unvalidated.** Clang compiles our FP16 ops correctly,
   confirming the type model and intrinsic names, but QEMU 8.2.2 cannot
   execute them (SIGILL even on `-cpu max`). Unblocked by QEMU ≥ 9.x or real
   `zvfh` hardware. `verify_toolchain.sh` probes at runtime and will begin
   executing FP16 automatically once available.
4. **Capability probes must consume their result.** A probe that discards its
   output gets dead-code-eliminated at `-O2`, executes nothing, exits 0, and
   reports the capability as present. Cost us one false "ready".

---

## Known Limitations (deliberate, documented)

| Limitation | Detail | Blocks |
|:---|:---|:---|
| **No INT32 accumulation chain** | Quantized accumulation terminates at INT16. Safe while `k·127² ≤ 32767`; long-k layers (BERT k=512) need `vwmacc_vx_i32m2` over `vint16m1_t` plus a `vint32m2_t` type | Phase 5 quantization of transformers |
| **FP16 execution unvalidated** | Compiles under Clang 20; QEMU 8.2.2 cannot run it. Needs QEMU ≥ 9.x or hardware | FP16 numerical validation only |
| **FP16 requires Clang** | GCC 13.2 (all Ubuntu 24.04 offers) has no `vfloat16m1_t` at all | Nothing — Clang is primary |
| **Ops use generic assembly format** | IR prints as `"rvv.vsetvli"(%0) <{...}>`, not the prettier `rvv.vsetvli %avl {sew=...}` shown in some docstrings. Round-trips correctly either way | Readability only |
| **No custom `assembly_format`** | Deferred — worth adding when hand-written `.mlir` test fixtures appear in Phase 3 | Nothing yet |

---

## Open Items

1. ~~**Licensing mismatch**~~ — **Resolved 2026-07-25** as open-core. The MIT
   code already public is the layer that should be open; the evidence engine
   (unwritten, therefore unconstrained) is the commercial core and belongs in a
   separate repository from its first commit.
2. **RISC-V board acquisition — now urgent, no longer deferrable.** The v2
   differentiator is a *timing* claim, and QEMU is not cycle-accurate, so the
   central result cannot be validated in simulation. Buy **K230 (VLEN 128,
   ~₹3,000)** and ideally **BananaPi F3 / SpaceMiT K1 (VLEN 256, ~₹5,000)**
   before Phase 5 — the whole novelty is that one bound covers multiple vector
   lengths, which needs two of them to demonstrate.
3. **File a provisional patent before publishing.** Framing must survive
   Indian Patents Act §3(k) ("computer programme per se"); needs an attorney.
4. **INT32 accumulation chain is now on the critical path**, not a nicety —
   Phase 7's error-bound engine cannot certify long-k layers without it.
5. **Create the private `nexora-evidence` repository** before the evidence
   engine's first line. Per the open-core decision it must never land in the
   public MIT repo, and separating it afterwards is far harder than starting
   it there.
6. **CI's wheel-contents check doesn't know about `nexora/ir`.** Adding a
   subpackage is exactly when hatchling packaging breaks silently. Verified
   manually this time; worth adding to the CI assertion list.

---

## Strategic Note — plan v1 → v2 (2026-07-25)

`implementation_plan.md` was rewritten after a literature review. v1 competed
on RVV kernel throughput; that space closed during the time v1 was being
written — [IREE's RISC-V microkernels](https://arxiv.org/html/2508.14899)
report ~50× GenAI decode gains, and TVM/SiFive are actively investing. A small
team without a hardware budget cannot win there.

v2 competes on **certifiability**: emitting machine-checkable evidence
(parametric WCET bounds, numerical error bounds on the lowered IR, memory
certificates, DO-178C-style traceability) alongside the code. Verifiers prove
things about idealized networks; compilers emit code with no evidence at all.
Nothing bridges the two, and that bridge is exactly what CEMILAC and DRDO
require.

Two factual errors in v1 were corrected: the CGO '25 paper is by **Lei,
Martínez and Castelló** (not "Giner et al."), and reports **10–35%** over
OpenBLAS (not 10–140%).

---

## Architecture Notes

- **Framework**: xDSL 0.69.0 (Python-native MLIR framework)
- **Pipeline**: PyTorch → torch-mlir → linalg → scf+arith+memref → custom RVV/Gemmini dialects → emitc → C
- **Output**: Human-readable C with RVV intrinsics (auditable, certifiable)
- **Cross-compiler**: Clang 20 primary (`-march=rv64gcv`, `rv64gcv_zvfh` for FP16); GCC 13.2 cross-check
- **Simulation**: QEMU 8.2.2, VLEN 128 and 256 to prove vector-length agnosticism

### Why the RVV dialect models C intrinsics, not assembly

Deliberate divergence from xDSL's built-in `riscv` dialect, which models
assembly-level instructions with register types. Ours models the **C intrinsic
API** (`vfloat32m1_t`, `__riscv_vfmacc_vf_f32m1`) so the downstream C compiler
handles register allocation and scheduling, and so our output is auditable C —
a requirement for defense and medical certification.

### Why `VsetvliOp` is `Pure`

The underlying `vsetvli` instruction is not pure — it writes the vtype/vl CSRs.
But we model the *intrinsic* `__riscv_vsetvl_e32m1(avl)`, a pure query returning
how many elements the hardware will process. Each RVV intrinsic carries its own
`vl` argument, so the C compiler re-establishes vtype per operation and there is
no cross-op CSR state for us to invalidate. Safe to CSE and DCE at our level.

---

## Tech Stack

| Component | Technology | Version |
|:---|:---|:---|
| Compiler framework | xDSL | 0.69.0 (pinned `>=0.24.0,<0.70.0`) |
| Language | Python | 3.10 floor, 3.13 primary |
| Build system | Hatchling | — |
| Testing | pytest | 9.1.1 |
| Type checking | Pyright | basic mode configured; also passes strict |
| Linting | Ruff | E, F, I, UP, B, SIM, RUF |
| Coverage | pytest-cov | 100% on `nexora/` |
| MLIR tools | LLVM/MLIR | 20.1.2 |
| RISC-V compilers | Clang / GCC | 20.1.2 / 13.2.0 |
| Simulator | QEMU | 8.2.2 |
| Dev environment | Windows + WSL2 Ubuntu 24.04 | — |
