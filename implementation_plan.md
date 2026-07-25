# Nexora Labs Compiler Stack — Implementation Plan (v2)

> **Revision**: 2026-07-25. This supersedes the v1 plan. The change is
> strategic, not cosmetic: v1 competed on RVV kernel throughput, a space that
> became crowded during the time v1 was being written. v2 competes on
> **certifiability** — the one axis where the incumbents produce nothing at all.
> Prior version is in git history (`eb46df5:implementation_plan.md`).

Building the **Nexora Certified Compiler**: an MLIR/xDSL pipeline that lowers
PyTorch/ONNX networks into optimized **RISC-V Vector (RVV) C micro-kernels**
*and*, for every artefact it emits, a **machine-checkable evidence bundle** —
worst-case timing bounds, numerical error bounds, memory-safety certificates,
and full source-to-object traceability.

---

## 1. The Thesis

> Everyone can generate fast edge-AI code. **Nobody can prove anything about
> the code they generated.** That is what keeps AI out of certified systems,
> and that is the product.

A neural network can be proven safe today. The binary that actually flies
cannot. Certification authorities do not accept "we tested it and the accuracy
was fine" — they require traceable evidence per artefact. Nexora produces that
evidence as a compiler output, mechanically, on every build.

---

## 2. Honest Competitive Assessment

The v1 plan's differentiator — "generate RVV micro-kernels that beat OpenBLAS"
— is no longer defensible. Verified against current literature:

| Project | Claim | Implication for us |
|:---|:---|:---|
| [IREE + RISC-V microkernels](https://arxiv.org/html/2508.14899) | ~50× GenAI decode improvement over upstream IREE | We cannot win on throughput |
| [Peccia et al. 2026](https://arxiv.org/pdf/2507.01457) | TVM/MetaSchedule probabilistic autotuning for RVV | Autotuning space taken |
| [Lei, Martínez, Castelló — CGO '25](https://arxiv.org/abs/2603.17800) | xDSL RVV lowering, **10–35%** over OpenBLAS | This is the approach v1 rebuilt |
| [Scalable Packed Layouts for VLA ML codegen](https://arxiv.org/pdf/2605.12445) | VLA layout code generation | Adjacent, taken |
| SiFive / TVM RFC / llama.cpp | Vendor + community RVV backends | Well-resourced incumbents |

**Correction to v1:** it attributed the CGO '25 paper to *"Giner et al."* and
claimed *"10–140% over OpenBLAS"*. The paper is by **Jie Lei, Héctor Martínez
and Adrián Castelló**, and reports **10–35%**. Both errors are corrected here.
Independently re-verify the figure against the PDF before external use.

**What none of them do:** emit any evidence about the correctness, timing or
memory behaviour of the code they produce.

### The structural gap

The field is cleanly split, and nothing bridges it:

```mermaid
graph LR
    subgraph VERIF["Verifiers — prove, but about an abstraction"]
        A["QEBVerif (CAV'23)<br/>ConstraintFlow<br/>QA-IBP"]
    end
    subgraph GAP["THE GAP"]
        G["deployed binary<br/>is unproven"]
    end
    subgraph COMP["Compilers — deploy, but prove nothing"]
        B["TVM · IREE<br/>xDSL/CGO'25<br/>SiFive"]
    end
    A -.->|"never reaches code"| G
    B -.->|"emits no evidence"| G
    style G fill:#fc8181,color:#fff
    style A fill:#667eea,color:#fff
    style B fill:#667eea,color:#fff
```

[QEBVerif](https://arxiv.org/pdf/2212.02781) proves quantization error bounds
on the *idealized network*. [ConstraintFlow](https://arxiv.org/pdf/2403.18729)
specifies and verifies DNN analyses. Neither touches emitted code. Meanwhile
[CEMILAC](https://drdo.gov.in/drdo/en/offerings/schemes-and-services/certification-services)
requires certification of **every** software component in Indian military
airborne platforms, and DO-178C Level A requires **source-to-object
traceability**.

**Nexora occupies the gap.**

---

## 3. Nexora Certified Compilation (NCC) — The Core IP

Every compilation emits two artefacts: the code, and the evidence.

```mermaid
graph TD
    M["model.onnx"] --> NX["Nexora Compiler"]
    NX --> C["kernel.c<br/>RVV intrinsics"]
    NX --> E["evidence.json<br/>machine-checkable"]
    E --> E1["WCET bound<br/>parametric in VLEN"]
    E --> E2["numerical error bound<br/>on the lowered IR"]
    E --> E3["memory certificate<br/>static, no malloc"]
    E --> E4["traceability matrix<br/>op → IR → C line → intrinsic"]
    C --> CC["riscv64 clang"]
    CC --> BIN["certified binary"]
    E --> DOSSIER["certification dossier<br/>CEMILAC / DO-178C"]
    style NX fill:#667eea,color:#fff
    style E fill:#f6ad55,color:#fff
    style DOSSIER fill:#48bb78,color:#fff
```

### 3.1 Parametric WCET for vector-length-agnostic kernels ⭐ primary novelty

The literature treats VLA as *hostile* to timing analysis: vector length is
unknown at compile time, so trip counts are unknown, so WCET is unbounded.
The time-predictable RISC-V work solves this with **custom hardware**
([MultiVic](https://www.arxiv.org/pdf/2511.05321)).

**Our inversion: we generate the strip-mining loop, so we know its structure
symbolically.** Phase 2 already established that every kernel must strip-mine:

```c
for (size_t i = 0; i < n; ) {
    size_t vl = __riscv_vsetvl_e32m1(n - i);
    /* body */
    i += vl;
}
```

Because the compiler emitted this, it knows the trip count exactly:

```
    trips(n, SEW, LMUL, VLEN) = ceil( n / VLMAX(SEW, LMUL, VLEN) )
    VLMAX = (VLEN * LMUL) / SEW

    WCET(VLEN) = C_prologue
               + trips(n, SEW, LMUL, VLEN) * C_body(SEW, LMUL)
               + C_epilogue
```

`C_body` is a bounded, branch-free straight-line block of known RVV
intrinsics — the dialect already models every one. So the compiler emits a
**closed-form WCET bound parametric in VLEN**, valid for K230 (128-bit) and
SpaceMiT K1 (256-bit) from a single compilation.

This turns VLA from a WCET obstacle into a WCET *enabler*. It is the strongest
patent and paper claim in the project.

### 3.2 Error bounds on the lowered IR, not the abstract network ⭐

Propagate interval/affine-arithmetic bounds through the **actual emitted
kernel**, including the `vnclip` shift amount and rounding mode our dialect
already carries as a property, and the INT16 accumulator width.

The distinction from QEBVerif is the whole point: QEBVerif bounds the error of
a *quantized network*; we bound the error of the *instruction sequence that
ships*, including the saturation and rounding semantics of the specific
intrinsics selected during lowering.

### 3.3 Memory-safety certificate

Static allocation plan with proven peak bound, no dynamic allocation anywhere,
and per-buffer bounds discharged at compile time. Directly answers the runtime
determinism requirement and is cheap to produce once the memory planner exists.

### 3.4 Traceability matrix

`model op ↔ MLIR op ↔ generated C line ↔ RVV intrinsic`, emitted mechanically.
This is the DO-178C Level A source-to-object requirement, and it is the single
most tedious artefact for a certification applicant to produce by hand.

> **Design constraint, non-negotiable:** traceability and WCET metadata are
> attached during **Phase 3 lowering**, not reconstructed afterwards. Bolting
> provenance onto a finished compiler is the standard way this fails.

---

## 4. What We Build vs. Use

| Component | Build/Use | Notes |
|:---|:---|:---|
| Model frontend | **USE** | `torch-mlir`, `onnx-mlir` |
| RVV + Gemmini dialects | **BUILT ✅** | Phase 2 complete — 24 + 10 ops |
| Micro-kernel generator | **BUILD** | Must emit provenance + loop structure metadata |
| Lowering passes → emitc | **BUILD** | Compiler-compiler-grade, traceability-carrying |
| C emission | **USE** | `mlir-translate --mlir-to-cpp` (LLVM 20, pinned) |
| Cross-compilation | **USE** | Clang 20 primary, GCC 13.2 cross-check |
| **WCET engine** | **BUILD ⭐** | Core IP — parametric bounds |
| **Error-bound engine** | **BUILD ⭐** | Core IP — interval/affine on lowered IR |
| **Evidence emitter + checker** | **BUILD ⭐** | Core IP — the product |
| **Traceability infrastructure** | **BUILD ⭐** | Core IP |
| Quantization engine | **BUILD** | Feeds the error-bound engine |
| Runtime | **BUILD** | Static memory, deterministic scheduling |
| SDK / Analyzer | **BUILD** | Packaging |

⭐ = the defensible moat. Note it is *not* the code generator.

---

## 5. Phased Implementation

Phases 1–2 are complete and verified (168 tests, 100% coverage, 0 type/lint
errors, toolchain 17/17). See `tracker.md`.

### Milestone A — Certified Kernel (Phases 3–5) · target ~8 weeks
> **Deliverable: paper #1 + provisional patent.** A GEMM kernel with a proven
> WCET bound validated against hardware.

#### Phase 3 — Micro-kernel generator with provenance (≈3 wk)
- `generators/microkernel.py` — parametric `mr × nr` strip-mined kernels
- `transforms/{rvv,memref,scf,arith}_to_emitc.py` — lowering to emitc
- **`ir/provenance.py`** — attach source location + loop-structure attributes
  through every rewrite. Built now, not later.
- Output: compiling, numerically correct C validated under QEMU at VLEN 128/256

#### Phase 4 — Evidence layer v1: traceability + memory (≈2 wk)
- `evidence/schema.py` — versioned, machine-checkable bundle format
- `evidence/traceability.py` — the traceability matrix
- `evidence/memory_cert.py` — static allocation proof, peak-RAM bound
- `evidence/checker.py` — **independent validator**; a third party must be able
  to check a bundle without trusting our compiler. This is what makes it
  *certifying* rather than merely *self-reporting*.

#### Phase 5 — Parametric WCET engine ⭐ (≈3 wk)
- `analysis/wcet.py` — symbolic trip counts from generated loop structure
- `analysis/cost_model.py` — per-intrinsic cost, calibrated on real hardware
- `analysis/vlen_parametric.py` — closed-form bound as a function of VLEN
- **Validation experiment (paper-critical):** measured worst-case cycles on a
  real board vs. predicted bound, across VLEN 128 and 256, showing the bound is
  *sound* (never under-predicts) and *tight* (low over-approximation)

### Milestone B — Certified Model (Phases 6–8) · target ~8 weeks
> **Deliverable: paper #2.** End-to-end certified compilation of a real network.

#### Phase 6 — Model frontend (≈2 wk)
`frontend/torch_ingest.py`, `frontend/onnx_ingest.py`, GEMM shape extraction,
provenance preserved from model op down.

#### Phase 7 — Quantization + error-bound engine ⭐ (≈3 wk)
- `optimizations/quantization.py` — INT8/FP16 PTQ with calibration
- **`analysis/error_bounds.py`** — interval/affine propagation over the lowered
  IR, honouring `vnclip` rounding mode and accumulator widths
- **Prerequisite:** the INT32 accumulation chain (`vwmacc_vx_i32m2` over
  `vint16m1_t`, plus a `vint32m2_t` type). Currently a documented Phase-2 gap;
  long-k layers are unsafe without it.

#### Phase 8 — Graph optimization + runtime (≈3 wk)
Fusion, layout, tiling; runtime with static memory planning and deterministic
scheduling. Every transform must **preserve or refresh** the evidence.

### Milestone C — Product & Dossier (Phases 9–11) · target ~6 weeks
- **Phase 9** — SDK, target profiles, Performance Analyzer, evidence *report*
  generator (human-readable PDF from the machine-checkable bundle)
- **Phase 10** — E2E pipeline; benchmark suite: sonar CNN (anchor), YOLOv8,
  BERT layer shapes, square GEMM
- **Phase 11** — Certification dossier pilot: sonar CNN first (NIO/Goa access),
  then CEMILAC-format artefacts for an airborne workload

### Long-term (unchanged in substance)
- **Phase 12** — FPGA prototyping, Gemmini via Chipyard
- **Phase 13** — Nexora NPU, co-designed with a compiler that by then has
  optimized for it for years

---

## 6. Hardware: the one purchase that matters

A WCET paper without hardware measurement is weak — reviewers will reject a
bound validated only in simulation, because QEMU is not cycle-accurate.

**Buy one board, early, before Phase 5:**

| Board | VLEN | Approx. | Role |
|:---|:---:|:---|:---|
| **Kendryte K230** | 128 | ₹3,000 | Primary WCET validation target |
| BananaPi F3 / SpaceMiT K1 | 256 | ₹5,000 | Second VLEN — proves *parametric* claim |

Ideally both (~₹8,000 total): the entire novelty claim is that one bound covers
multiple VLENs, and demonstrating that needs two vector lengths. This is the
project's only meaningful hardware dependency.

---

## 7. Publication Strategy

| # | Paper | Venue | Gated by |
|:--|:---|:---|:---|
| 1 | Parametric WCET bounds for VLA neural kernels from compiler-generated strip-mining | **LCTES**, EMSOFT, RTSS, DATE | Milestone A + board measurements |
| 2 | Certified compilation for edge AI: evidence bundles from model to binary | **CGO**, CC, MLSys | Milestone B |
| 3 | Sound quantization error bounds over lowered vector IR | CAV, VMCAI, FMCAD | Phase 7 |
| 4 | Experience report: certifying an AUV sonar CNN | DASC, SafeComp | Phase 11 |

Paper 1 is the flagship: a crisp, novel, verifiable claim with a clean
experiment. Target it deliberately.

---

## 8. Intellectual Property

**Patentable core** — a *method*, not a program, which matters:
> A method for deriving worst-case execution time bounds, parametric in
> hardware vector length, for vector-length-agnostic neural network kernels, by
> deriving symbolic loop trip counts from compiler-generated strip-mining
> structure and composing them with per-instruction cost models.

**Honest caveat:** Indian Patents Act **§3(k)** excludes "a computer programme
per se." Claims must be framed as a technical process yielding a technical
effect — here, a guaranteed timing bound enabling real-time system
certification. Get a patent attorney with §3(k) experience; do not self-file
the complete specification.

**Sequence:**
1. **Provisional first, before publishing** (India ~₹1,600 startup/individual;
   US micro-entity ~$130). Buys 12 months.
2. Paper submission *after* the provisional is filed.
3. Complete specification within 12 months, informed by reviewer feedback.

**Also worth knowing:** DO-178C tool qualification (**DO-330**) applies to the
compiler itself. Once Nexora is qualified as a development tool for a
programme, switching cost becomes enormous. That is a deeper moat than any
performance number.

---

## 9. Licensing — resolving the open question

v1 left this open; the code already pushed to a public repo under **MIT**
forces a decision, and MIT cannot be retracted for what is already published.

**That turns out to be the right split anyway — open-core:**

| Layer | License | Rationale |
|:---|:---|:---|
| Dialects, micro-kernel generator, lowering passes, runtime | **MIT / Apache-2.0** (already public) | Commoditized — IREE/TVM give this away. Openness drives adoption and ecosystem trust, which is exactly what a DIR-V-aligned project needs |
| **Evidence engine: WCET, error bounds, checker, dossier generation** | **Commercial** | The moat. Not yet written, so licensing is unconstrained |

The already-published MIT code is the part that *should* be open. The
certification layer — the part with the margin — is still unwritten. Keep it in
a separate repository from day one.

---

## 10. Business Model

Ordered by time-to-revenue:

| # | Stream | Model | Margin |
|:--|:---|:---|:---|
| 1 | **Certification dossier NRE** | Per-programme engagement: deliver evidence artefacts for a customer's model + target. Defence/medical pay premium for certification support | Very high |
| 2 | **Evidence engine licence** | Per-seat or per-programme annual | >85% |
| 3 | **Runtime royalty** | Per-unit on deployed devices | >90% |
| 4 | **Tool qualification support** | DO-330 / CEMILAC qualification packages | Very high |
| 5 | **Support + SLA contracts** | Annual, required by defence primes | High |
| 6 | Hardware IP licensing | Long-term, post-NPU | >90% |

**Why this beats the v1 model:** v1 sold performance, which is a number a
competitor can beat next quarter. v2 sells *certification evidence*, which is
a regulatory requirement with switching costs measured in programme-years.

### Target customers, in order of reachability

1. **NIO (Goa)** — Maya AUV, sonar CNN. Local, and the sequenced anchor.
2. **Rekise Marine / GSL** — funded, actively integrating autonomy.
3. **iDEX / ADITI** — funds exactly this capability gap.
4. **CEMILAC-regulated primes** — the formal certification proof-point.
5. **C-DAC (VEGA), IIT-M (SHAKTI), Mindgrove, InCore** — indigenous RISC-V
   silicon that needs a certifiable software story. Note
   [THEJAS64 was fabricated at SCL Chandigarh](https://ddnews.gov.in/en/india-unveils-dhruv64-pioneering-a-self-reliant-chip-ecosystem/);
   every one of these chips needs a compiler, and none has a certification path.

---

## 11. Verification Plan

Existing gates (all currently green) continue to apply: pytest with 100%
coverage on `nexora/`, pyright, ruff, shellcheck, and `verify_toolchain.sh`.

**New, evidence-specific gates:**

- [ ] Every emitted bundle validates against `evidence/schema.py`
- [ ] The independent checker accepts valid bundles and **rejects tampered
      ones** — including a bundle whose WCET was hand-edited downward
- [ ] **WCET soundness**: measured cycles ≤ predicted bound on hardware, over
      the full benchmark suite, at both VLEN 128 and 256. A single violation
      invalidates the central claim and must fail CI.
- [ ] **WCET tightness**: report over-approximation ratio; track it as a metric
- [ ] **Error-bound soundness**: measured max deviation ≤ predicted bound
      across the calibration set
- [ ] Traceability matrix is complete and bidirectional — no orphan C lines,
      no unmapped model ops
- [ ] Evidence survives every graph transform (fusion must not silently
      invalidate a bound)

---

## 12. Risks

| Risk | Severity | Mitigation |
|:---|:---|:---|
| WCET bounds too loose to be useful | **High** | Measure tightness from Phase 5 day one; a 10× over-approximation is a failed result. Report it honestly if so |
| Micro-architectural timing (cache, branch prediction) breaks compositionality | **High** | Target in-order cores (C908) where timing is compositional; state the assumption explicitly in the paper |
| §3(k) blocks the patent | Medium | Frame as technical process; attorney review before filing |
| No board access → weak paper | Medium | ₹8,000 purchase; do it before Phase 5 |
| Incumbent adds an evidence layer | Low–Medium | 2–3 year lead; certification is culturally alien to performance-first projects |
| Scope explosion | **High** | Milestone A alone is a publishable, patentable result. Ship it before starting B |

---

## 13. References

| Resource | Relevance |
|:---|:---|
| [Lei, Martínez, Castelló — CGO '25](https://arxiv.org/abs/2603.17800) | RVV codegen via xDSL — the Phase 3 foundation (10–35% vs OpenBLAS) |
| [QEBVerif (CAV '23)](https://arxiv.org/pdf/2212.02781) | Quantization error bound verification — contrast: network-level, not code-level |
| [MultiVic](https://www.arxiv.org/pdf/2511.05321) | Time-predictable RISC-V NN inference — contrast: solves in hardware |
| [IREE RISC-V microkernels](https://arxiv.org/html/2508.14899) | Performance incumbent — why we do not compete on throughput |
| [Peccia et al. — RVV tensor optimization](https://arxiv.org/pdf/2507.01457) | TVM autotuning for RVV — adjacent prior art |
| [ConstraintFlow](https://arxiv.org/pdf/2403.18729) | DSL for DNN analysis verification |
| [Scalable Packed Layouts for VLA ML codegen](https://arxiv.org/pdf/2605.12445) | VLA codegen prior art |
| [CEMILAC certification services](https://drdo.gov.in/drdo/en/offerings/schemes-and-services/certification-services) | Indian airborne software certification authority |
| [DIR-V Symposium](https://dirv.iitm.ac.in/) | Indian RISC-V ecosystem |
| [xDSL](https://github.com/xdslproject/xdsl) · [torch-mlir](https://github.com/llvm/torch-mlir) · [Gemmini](https://github.com/ucb-bar/gemmini) | Build dependencies |
