# Nexora — 10-Week Execution Roadmap

> **Objective**: one provisional patent, one published paper, and a working
> demo that Indian defence and RISC-V organisations can evaluate.
>
> **Method**: build the smallest thing that produces a defensible result.
> Everything not on this page is deferred. Strategy lives in
> `implementation_plan.md`; status lives in `tracker.md`.

---

## The Decision

**Build one thing: `nexora-wcet` — parametric worst-case execution time bounds
for vector-length-agnostic RVV neural kernels, validated on two real boards.**

Not the frontend. Not quantization. Not the runtime. Not the SDK. Not Gemmini.
Those are all real work and all deferred, because a compiler that proves *one*
thing completely beats one that half-proves four, and because this single
result is simultaneously patentable, publishable, and demonstrable.

### Why this specific result

Vector-length-agnostic code is treated across the literature as hostile to
timing analysis, because vector length is unknown at compile time. The
time-predictable RISC-V work solves it with custom silicon. **We generate the
strip-mining loop, so we already know the trip count symbolically:**

```
    VLMAX(SEW, LMUL, VLEN) = (VLEN * LMUL) / SEW
    trips(n)               = ceil( n / VLMAX )
    WCET(VLEN)             = C_pro + trips(n) * C_body + C_epi
```

One compilation, one closed-form bound, valid on both a 128-bit K230 and a
256-bit K1. That inversion — VLA as the *enabler* of timing analysis rather
than the obstacle — is the whole contribution.

---

## Do This Week (blocking — everything else waits on it)

- [ ] **Order two boards.** Shipping is the long pole; nothing else is blocked
      by money.
  - Kendryte K230 — VLEN 128 — ~₹3,000
  - BananaPi F3 (SpaceMiT K1) — VLEN 256 — ~₹5,000

  Both, not one. The claim is *"one bound covers multiple vector lengths"*;
  demonstrating it requires two vector lengths. A single board makes the
  central result unverifiable.

- [ ] **Independently verify the CGO '25 figure** (10–35% over OpenBLAS,
      Lei/Martínez/Castelló). It is cited in our plan; confirm from the PDF.

- [ ] **Create the private `nexora-evidence` repository.** The evidence engine
      is the commercial core and must never be committed to the public
      MIT-licensed repo. Separate it before the first line exists, not after.

---

## Weeks 1–3 — Phase 3: kernel generator + C emission

Foundation. Needed regardless of strategy.

- Parametric GEMM micro-kernel generator (`mr × nr`, FP32 and INT8)
- Lowering passes: RVV/memref/scf/arith → emitc
- `mlir-translate` → C, cross-compiled, numerically validated under QEMU
- **Provenance attributes attached during lowering** — source location and
  loop-structure metadata carried through every rewrite

> Provenance is built now because reconstructing it later is how this fails.
> The WCET engine consumes loop-structure metadata; if lowering discards it,
> Phase 5 has nothing to analyse.

**Exit**: generated GEMM C compiles and produces correct results at VLEN 128
and 256 under QEMU.

---

## Weeks 4–5 — Cost model + measurement harness ⚠ GO / NO-GO

The de-risking checkpoint. Do this *before* writing the analysis engine.

- Cycle-counting harness on real hardware (`rdcycle`)
- Per-intrinsic cost calibration for the C908 (K230) and K1
- Measure actual worst-case cycles across kernel shapes and both VLENs

### The gate

Compute the over-approximation ratio `predicted / measured` using a
back-of-envelope bound before building the full engine.

| Ratio | Verdict |
|:---|:---|
| **< 2×** | Excellent. Proceed — this is a strong paper. |
| **2–4×** | Publishable. Proceed, and report tightness honestly. |
| **> 10×** | **Stop.** The bound is too loose to be useful. Re-scope before investing three more weeks. |

A loose bound is a real possible outcome, not a failure of effort. Finding out
in week 5 costs two weeks; finding out in week 10 costs the paper.

**Mitigation if loose**: target in-order cores only (C908 is in-order, so
timing is compositional), pin the cache state, and state the micro-architectural
assumptions explicitly. Out-of-order cores are out of scope — say so.

---

## Weeks 6–7 — Phase 5: the WCET engine

- `analysis/wcet.py` — symbolic trip counts from generated loop structure
- `analysis/cost_model.py` — calibrated per-intrinsic costs
- `analysis/vlen_parametric.py` — closed-form bound as a function of VLEN
- `evidence/` — bundle schema + **independent checker**

> The independent checker is what makes this *certifying* rather than
> *self-reporting*. A third party must be able to validate a bundle without
> trusting our compiler. Include a test that a hand-edited bound is rejected.

**Exit — the two experiments the paper lives on:**

1. **Soundness**: measured ≤ predicted, on every kernel, at both VLENs, with
   zero violations. One violation invalidates the claim.
2. **Tightness**: over-approximation ratio reported per kernel shape.

---

## Week 8 — Write both documents

Write the patent and the paper from the same results, in this order.

**Provisional patent draft** — a *method*, framed to survive Indian Patents
Act §3(k) ("computer programme per se" is excluded):

> A method for deriving worst-case execution time bounds, parametric in
> hardware vector length, for vector-length-agnostic neural network kernels, by
> deriving symbolic loop trip counts from compiler-generated strip-mining
> structure and composing them with per-instruction cost models.

Frame as a technical process producing a technical effect — a guaranteed timing
bound enabling real-time certification. Not "a program that computes a number."

**Paper draft** — one claim, two experiments, one honest limitations section.

---

## Week 9 — File, then publish. This order is not optional.

1. **File the provisional patent.** India ~₹1,600 (startup/individual); US
   micro-entity ~$130. Buys 12 months to file the complete specification.
2. **Only then** post the arXiv preprint.

> Publishing before filing can destroy patentability. India offers a limited
> grace period under §31, but it is narrow and **most jurisdictions including
> the EPO offer none**. Do not rely on it. File first — it costs ₹1,600 and a
> few days.

**Budget reality**: the provisional is cheap; the complete specification with
an attorney is ~₹50k–₹1L. File the provisional now, then decide on the complete
spec after you see how the paper is received. That is the financially sensible
sequence for a student.

---

## Week 10+ — Publish and reach the ecosystem

### Venue strategy — workshop first, deliberately

1. **CARRV** (Computer Architecture Research with RISC-V, co-located with
   ISCA/MICRO) — the natural home for RISC-V work, less competitive than a top
   conference, and it puts you inside the RISC-V community that contains
   C-DAC, IIT-M and the DIR-V startups. For a first paper this is the right
   target: it is a credential *and* a network.
2. **Then the full paper**: LCTES, EMSOFT, RTSS, RTAS or DATE. Check current
   deadlines directly — they move, and I would rather you verify than take a
   date from me.
3. **arXiv preprint** immediately post-filing, so the work is citable and
   timestamped regardless of review cycles.

### Indian ecosystem, in order of reachability

| Target | Why | Action |
|:---|:---|:---|
| **DIR-V Symposium** ([dirv.iitm.ac.in](https://dirv.iitm.ac.in/)) | Where C-DAC, IIT-M, Mindgrove, InCore all are | Submit a talk/poster |
| **NIO, Dona Paula** | Local to Goa; Maya AUV sonar workloads | Ask for representative layer shapes for the benchmark suite — a small, concrete, easy-to-say-yes-to request |
| **iDEX / ADITI** | Funds exactly this capability gap | Watch for a matching challenge statement |
| **C-DAC (VEGA), Mindgrove, InCore** | Indigenous silicon with no certification story | Approach *after* the paper exists |

> Lead with the paper, never with the pitch. A published, hardware-validated
> result from a student gets a meeting; an unpublished compiler does not.

---

## Explicitly Deferred

Not abandoned — sequenced. Do not touch these before week 10.

| Deferred | Until |
|:---|:---|
| torch-mlir / ONNX frontend | Milestone B |
| Quantization engine + error bounds | Milestone B (needs the INT32 accumulation chain first) |
| Runtime, memory planner, HAL | Milestone C |
| SDK, target profiles, Analyzer | Milestone C |
| Gemmini lowering, FPGA, NPU | Long-term |
| Beating OpenBLAS on throughput | **Never** — that contest is lost, and winning it is not the product |

---

## Success Criteria

- [ ] Two boards in hand, cycle-counting harness working
- [ ] GEMM kernels generated, compiled, numerically correct at both VLENs
- [ ] Over-approximation ratio measured and **< 4×**
- [ ] Zero soundness violations across the benchmark suite
- [ ] Evidence bundle validates; tampered bundle rejected
- [ ] Provisional patent filed
- [ ] Preprint public, workshop paper submitted
- [ ] One conversation started with NIO or a DIR-V participant
