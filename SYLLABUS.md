# Nexora — Learning Syllabus

> For a CSE background (Python, C++, OS, DSA) with no compiler or electronics
> coursework. Sequenced to run **in parallel with** `ROADMAP.md`, so every
> topic arrives in the week you need it.
>
> Budget assumption: **~1–1.5 hrs/day, ~10 hrs/week**. That is roughly 100
> hours across the 10 weeks. It is enough *only* because the scope below is
> aggressively cut.

---

## 0. Read This First — What You Can Skip

Standard compiler courses spend most of their time on things this project
never touches. MLIR gives you the parser, and Clang does the backend. You are
building a **middle-end**, and only one part of it.

| Classic compiler topic | Need it? | Why |
|:---|:---:|:---|
| Lexing, regex→NFA→DFA | ❌ | MLIR parses for you |
| Grammars, LL/LR, parser generators | ❌ | Same |
| AST construction, symbol tables, scoping | ❌ | Same |
| Type checking / inference algorithms | ❌ | xDSL's IRDL verifies for you — you already wrote these verifiers |
| SSA *construction* (phi placement, dominance frontiers) | ⚠️ concept only | You *consume* SSA. Understand what it means; never implement it |
| Register allocation, instruction scheduling | ❌ | Clang does this. You emit C |
| Garbage collection, JIT, runtime systems | ❌ | Not applicable |
| Linking, loading, object formats | ❌ | Toolchain handles it |
| **Loop transformations** (tiling, strip-mining, fusion, unrolling) | ✅✅✅ | **This is your entire job** |
| **IR design + rewrite patterns** | ✅✅✅ | You've already started |
| **Data dependence** | ✅✅ | Needed to know a transform is legal |

**Do not read the Dragon Book cover to cover.** If you want one compiler book,
use *Engineering a Compiler* (Cooper & Torczon) and read only Ch. 8–10
(optimization, dataflow analysis, loop transforms).

---

## The Four Tracks

| Track | Weight | Why it matters here |
|:---|:---:|:---|
| **A. Vector architecture (RVV)** | 30% | You cannot generate code for hardware you don't understand |
| **B. High-performance GEMM** | 20% | The micro-kernel *is* the product's hot path |
| **C. MLIR / xDSL** | 20% | Your implementation substrate |
| **D. WCET & real-time** | 30% | **Your differentiator.** Least covered by any CSE curriculum, highest value to you |

Track D is where your competitive advantage comes from. Nobody in your peer
group will know it. Give it real time.

---

## Week-by-Week

### Week 0 (now, while boards ship) — Track A: the RVV programming model

**This is the highest-priority week.** You cannot write the Phase 3 generator
without internalising this.

Learn:
- RISC-V base ISA shape (RV64GC) — registers, load/store, calling convention
- **VLEN, SEW, LMUL, VLMAX** and how they relate:
  `VLMAX = (VLEN × LMUL) / SEW`
- `vsetvli` semantics — **why it returns `min(avl, VLMAX)`, not `avl`**
- The vector-length-agnostic (VLA) programming model and strip-mining
- Tail handling — why VLA removes the need for scalar epilogues
- Vector register grouping (LMUL) and the SEW/LMUL ≤ ELEN constraint you
  already encoded in `rvv.py`

Resources:
- **RISC-V "V" Vector Extension Specification** — `github.com/riscv/riscv-v-spec`.
  Read §2 (config), §3 (vector registers), §6 (`vsetvli`), §7 (loads/stores).
  Skip the encoding tables.
- **rvv-intrinsic-doc** — `github.com/riscv-non-isa/rvv-intrinsic-doc`. This is
  the API you are generating. Keep it open permanently.
- *Computer Architecture: A Quantitative Approach* (Hennessy & Patterson),
  **Ch. 4 only** — data-level parallelism / vector processors.

**Self-check — you're ready when you can answer without looking:**
1. On a 128-bit VLEN machine, what does `__riscv_vsetvl_e32m1(20)` return? Why?
2. Why is `e64mf8` illegal? *(You wrote this verifier — now understand it.)*
3. Why does the same binary run correctly on K230 and K1?

> Your own code is the best textbook here. Re-read
> `nexora/dialects/rvv.py` and `scripts/verify_toolchain.sh` — the kernels in
> that script are a working RVV tutorial you already own.

---

### Weeks 1–3 — Tracks B + C, alongside Phase 3

#### Track B — How fast GEMM actually works

Everything in a neural network reduces to GEMM. Understanding *why* the
micro-kernel has the shape it has is Phase 3.

- The **BLIS / GotoBLAS 5-loop nest** — the canonical blocked GEMM structure
- Why blocking exists: register file → L1 → L2 → L3 → DRAM
- The `mr × nr` micro-kernel and register-blocking
- Packing, and why data layout dominates performance
- **im2col** — how convolution becomes GEMM
- Arithmetic intensity and the **roofline model**

Resources:
- 📄 **Goto & van de Geijn, "Anatomy of High-Performance Matrix
  Multiplication"** (ACM TOMS, 2008). **The single most important paper for
  Phase 3.** Read it twice.
- BLIS papers / `github.com/flame/blis` — the retargetable framework this
  design descends from
- *How To Optimize GEMM* (`github.com/flame/how-to-optimize-gemm`) — hands-on

**Do this exercise:** write a naive C GEMM, then optimize it by hand in stages
(loop order → blocking → register tiling → RVV intrinsics), measuring each
step. Two days of work, and it will teach you more than any reading.

#### Track C — MLIR / xDSL

- Dialects, operations, types, attributes, traits, regions
- **Progressive lowering** — the central MLIR philosophy
- Rewrite patterns and the conversion framework
- The `emitc` dialect (your output target)
- `scf` (structured control flow), `memref`, `arith`, `linalg` basics

Resources:
- **MLIR Toy Tutorial** (`mlir.llvm.org/docs/Tutorials/Toy/`) — Ch. 1–7. Work
  through it; don't just read
- **xDSL docs + notebooks** (`xdsl.readthedocs.io`) — your actual framework
- MLIR `emitc` and `scf` dialect docs
- 📄 Lattner et al., **"MLIR: Scaling Compiler Infrastructure for Domain
  Specific Computation"** (CGO 2021) — the design rationale

**Self-check:** explain why we lower `rvv.vfmacc_vf_f32m1` →
`emitc.call_opaque` rather than emitting text directly.

---

### Weeks 3–5 — Track D: WCET & real-time ⚠ start before you need it

**Begin this in week 3, not week 6.** This is your differentiator and the
subject you have zero background in. It needs runway.

Learn, in order:
1. **Hard vs soft real-time**; why average performance is irrelevant
2. **WCET analysis approaches**: static analysis vs measurement-based vs hybrid
3. **The basic block / CFG** view of a program for timing
4. **IPET** (Implicit Path Enumeration Technique) — the standard ILP
   formulation of WCET
5. **Loop bounds** — the hard part of WCET in general, and **the part you get
   for free**, because you generate the loop and know its trip count
6. **Timing anomalies** and **timing compositionality** — why in-order cores
   are analysable and out-of-order ones largely are not
7. **Cache analysis** — must/may analysis, persistence
8. Pipeline modelling basics

Resources:
- 📄 **Wilhelm et al., "The Worst-Case Execution-Time Problem — Overview of
  Methods and Survey of Tools"** (ACM TECS, 2008). **The foundational survey.
  Read it completely.** This one paper is most of Track D.
- *Hard Real-Time Computing Systems* (Buttazzo) — Ch. 1–4 for scheduling
  context
- **OTAWA** and **Heptane** — open-source WCET tools. Read their docs to see
  how real WCET analysers are structured
- 📄 **MultiVic** (arXiv 2511.05321) — time-predictable RISC-V for NN
  inference. Know it well: it is the closest prior art, and your paper must
  articulate the difference (they solve it in *hardware*, you solve it in the
  *compiler*)

**Micro-architecture you need for the timing model:**
- In-order vs out-of-order pipelines
- Why the **C908 (K230) being in-order** is what makes your bound sound
- Cache hierarchy, associativity, replacement policy
- Memory latency and why DRAM access dominates worst cases

**Self-check — these become your paper's limitations section:**
1. Why is WCET on an out-of-order superscalar core near-intractable?
2. What is a timing anomaly, and why does it break compositional analysis?
3. Why is loop-bound determination usually WCET's hardest problem — and why is
   it *not* a problem for us?

> Question 3 is your entire contribution. If you can answer it crisply in three
> sentences, you can write the paper.

---

### Weeks 6–8 — writing, and just-in-time reading

- **Interval arithmetic** and **affine arithmetic** (Track D½) — needed later
  for error bounds. Skim now, deep-dive in Milestone B
- Read 3–4 papers from your target venue (CARRV / LCTES / EMSOFT) purely for
  **structure**: how they state a claim, present experiments, and scope
  limitations
- 📄 **Lei, Martínez, Castelló** (arXiv 2603.17800) — read *critically*. It is
  your closest neighbour; you must be able to say precisely what you add

---

## Deferred to Milestone B (do not start now)

| Topic | Resource |
|:---|:---|
| Quantization theory | 📄 Jacob et al., *"Quantization and Training of NNs for Efficient Integer-Arithmetic-Only Inference"* (CVPR 2018) — the foundational paper |
| Practical quantization | 📄 Nagel et al., *"A White Paper on Neural Network Quantization"* (arXiv 2106.08295) |
| Fixed-point arithmetic | Q-format notation, saturation, rounding modes |
| Error-bound verification | 📄 **QEBVerif** (arXiv 2212.02781) — know exactly how you differ |
| IEEE 754 | Rounding modes, why FP addition isn't associative |
| Polyhedral compilation | Only if tiling gets sophisticated. Probably never |
| Systolic arrays / Gemmini | 📄 Gemmini paper (arXiv 1911.09925) — Phase 12+ |

---

## On the "ENTC part"

You do not need an electronics degree. You need exactly three things from that
side, and they're all in Track A/D above:

1. **Computer architecture** — pipelines, caches, memory hierarchy, vector
   units. This is CSE's own architecture course, just taken seriously.
2. **The RVV programming model** — an ISA, which is a software interface.
3. **Timing behaviour of in-order pipelines** — for the WCET cost model.

You need **zero** of: circuit design, VLSI, semiconductor physics, RTL/Verilog,
signal processing, electromagnetics. Those matter only if you ever reach the
NPU phase, which is years away and a different team.

If you want context on the sonar application domain, an afternoon on "what a
side-scan sonar image is" is sufficient. You are compiling the model, not
designing it.

---

## How To Study This

1. **Build first, read second.** Hit a wall, then read the specific thing that
   unblocks you. Reading ahead without a problem to attach it to doesn't stick.
2. **Your repo is a textbook.** `rvv.py`, `verify_toolchain.sh` and the
   round-trip tests encode most of Track A already. Re-read them as study
   material.
3. **Keep a `notes/` directory.** Write down what you learn in your own words —
   most of it becomes your paper's background section, and you'll be glad not
   to reconstruct it in week 8.
4. **One paper properly beats ten skimmed.** If you read only three things this
   entire project, make them: **Goto & van de Geijn** (GEMM), **Wilhelm et al.**
   (WCET), and **Lei et al.** (your closest neighbour).
5. **Explain it out loud.** If you can't explain LMUL or timing
   compositionality to a friend, you don't have it yet.

---

## Minimum Viable Reading List

If everything else gets dropped, these three papers plus two specs:

| # | What | Why |
|:--|:---|:---|
| 1 | 📄 Goto & van de Geijn — *Anatomy of High-Performance Matrix Multiplication* | Phase 3 is an implementation of this |
| 2 | 📄 Wilhelm et al. — *The WCET Problem* | Phases 5–7 are an application of this |
| 3 | 📄 Lei, Martínez, Castelló — *RVV Code Generation via xDSL* | Your baseline and closest prior art |
| 4 | 📘 RISC-V V Extension Spec §2, 3, 6, 7 | The hardware contract |
| 5 | 📘 rvv-intrinsic-doc | The API you emit |
