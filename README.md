<div align="center">

# Nexora

### The edge AI compiler you can **certify**

*An MLIR/xDSL compiler that lowers neural networks to RISC-V Vector code —
and proves things about the code it generated.*

[![CI](https://github.com/hopepranav08/nexora/actions/workflows/ci.yml/badge.svg)](https://github.com/hopepranav08/nexora/actions/workflows/ci.yml)
[![License: MIT](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)
[![Python 3.10+](https://img.shields.io/badge/python-3.10%2B-blue.svg)](https://www.python.org/)
[![Built on xDSL](https://img.shields.io/badge/built%20on-xDSL%20%2F%20MLIR-orange.svg)](https://github.com/xdslproject/xdsl)
[![Target: RISC-V RVV](https://img.shields.io/badge/target-RISC--V%20RVV%201.0-8A2BE2.svg)](https://github.com/riscv/riscv-v-spec)

</div>

---

## The problem

> Everyone can generate fast edge-AI code.
> **Nobody can prove anything about the code they generated.**

A neural network can be formally verified today. The binary that actually flies
cannot. Certification authorities don't accept *"we tested it and the accuracy
was fine"* — they require traceable evidence per artefact. That gap is why AI
stays out of certified systems: aircraft, submarines, medical devices.

The field is split cleanly in two, and nothing bridges it:

```mermaid
graph LR
    subgraph V["Verifiers"]
        A["QEBVerif · ConstraintFlow<br/><i>prove things about an<br/>idealized network</i>"]
    end
    subgraph G["◆ THE GAP ◆"]
        X["the deployed binary<br/>is unproven"]
    end
    subgraph C["Compilers"]
        B["TVM · IREE · SiFive<br/><i>emit code, prove<br/>nothing about it</i>"]
    end
    A -.->|never reaches code| X
    B -.->|emits no evidence| X
    style X fill:#ef4444,color:#fff,stroke:#991b1b
    style A fill:#6366f1,color:#fff
    style B fill:#6366f1,color:#fff
```

**Nexora occupies the gap.**

---

## What Nexora does differently

Every compilation emits **two** artefacts: the code, and the evidence.

```mermaid
graph TD
    M["model.onnx"] --> NX["Nexora Compiler"]
    NX --> CODE["kernel.c<br/><i>RVV intrinsics</i>"]
    NX --> EV["evidence.json<br/><i>machine-checkable</i>"]
    EV --> E1["⏱ WCET bound<br/>parametric in VLEN"]
    EV --> E2["± numerical error bound<br/>on the lowered IR"]
    EV --> E3["▣ memory certificate<br/>static, no malloc"]
    EV --> E4["⇄ traceability matrix<br/>op → IR → C line"]
    CODE --> BIN["riscv64 binary"]
    EV --> DOS["certification dossier<br/>CEMILAC · DO-178C"]
    style NX fill:#6366f1,color:#fff
    style EV fill:#f59e0b,color:#fff
    style DOS fill:#10b981,color:#fff
```

The intended shape of that second artefact — **schematic, not measured**; the
engine that produces it is Phase 5:

```jsonc
{
  "kernel": "gemm_f32_m1n4",
  "wcet": {
    "formula": "C_pro + ceil(m / (m_vregs * VLMAX)) * (C_out + k * C_in) + C_epi",
    "cycles":  { "vlen_128": "<derived>", "vlen_256": "<derived>" },
    "soundness": "measured <= predicted, checked on hardware in CI"
  },
  "memory":       { "static_bytes": "<planned>", "dynamic_allocations": 0 },
  "traceability": { "gemm_f32_m1n4.op0007": { "role": "fma", "c_line": 88 } }
}
```

The `traceability` entry is the one part that exists today — those IDs and roles
are what [`nexora/ir/provenance.py`](nexora-compiler/nexora/ir/provenance.py)
already emits.

### The core idea: vector-length agnosticism as a *timing* advantage

RVV code is **vector-length agnostic** — one binary runs on any vector width.
The literature treats this as *hostile* to timing analysis: if vector length is
unknown at compile time, so is the loop trip count. Existing work solves it with
[custom silicon](https://www.arxiv.org/pdf/2511.05321).

**But we generate the strip-mining loop, so we know its trip count symbolically:**

```
VLMAX(SEW, LMUL, VLEN) = (VLEN × LMUL) / SEW
trips(n)               = ⌈ n / VLMAX ⌉
WCET(VLEN)             = C_pro + trips(n) × C_body + C_epi
```

One compilation → one closed-form bound → valid on a 128-bit K230 **and** a
256-bit SpaceMiT K1. Vector-length agnosticism becomes the *enabler* of timing
analysis rather than the obstacle.

---

## Status

Honest state of the build. This is a young project — the differentiator above
is **designed and specified, not yet implemented.**

| Phase | What | Status |
|:---|:---|:---|
| 1 | Environment, packaging, CI, toolchain | ✅ **Complete** |
| 2 | Custom RVV + Gemmini MLIR dialects | ✅ **Complete** |
| 3 | Micro-kernel generator + provenance | 🔨 **In progress** — 1/5 components |
| 4 | Evidence layer (traceability, memory cert) | ⬜ Planned |
| 5 | **Parametric WCET engine** ⭐ | ⬜ Planned — the differentiator |
| 6–8 | Model frontend, quantization, runtime | ⬜ Planned |
| 9–11 | SDK, benchmarks, certification dossier | ⬜ Planned |

<div align="center">

**194 tests** · **100% coverage** · **0 type errors** (pyright strict) · **0 lint errors** · **CI green** on Ubuntu + Windows × Python 3.10 + 3.13

</div>

### Verified today, on real toolchains

Not claimed — measured by [`verify_toolchain.sh`](nexora-compiler/scripts/verify_toolchain.sh),
which cross-compiles kernels built from the exact intrinsics the dialect emits
and runs them under QEMU:

| Precision | Clang 20 | GCC 13 | Executes @ VLEN 128 + 256 |
|:---|:---:|:---:|:---:|
| FP32 | ✅ | ✅ | ✅ |
| INT8 (quantized pipeline) | ✅ | ✅ | ✅ |
| FP16 (`zvfh`) | ✅ | ❌ no `vfloat16m1_t` | ⚠️ QEMU 8.2 lacks `zvfh` |

---

## Quick start

```bash
git clone https://github.com/hopepranav08/nexora.git
cd nexora/nexora-compiler

python -m pip install -e ".[dev]"
python -m pytest          # 194 passed
python -m pyright         # 0 errors
python -m ruff check .    # All checks passed!
```

The Python compiler runs natively on Windows, macOS and Linux — no RISC-V
hardware needed. To **compile and run** generated code you also need the
cross-toolchain:

```bash
bash scripts/setup_wsl_toolchain.sh   # LLVM 20, Clang, RISC-V GCC, QEMU
bash scripts/verify_toolchain.sh      # cross-compiles + runs at both VLENs
```

See [`setup_wsl.md`](setup_wsl.md) for the full environment guide.

---

## Architecture

```mermaid
graph TD
    A["PyTorch / ONNX"] --> B["torch-mlir frontend"]
    B --> C["MLIR linalg"]
    C --> D["graph optimizer<br/>fusion · layout · tiling"]
    D --> E["scf + arith + memref"]
    E --> F["★ Nexora RVV dialect<br/>24 ops · 8 vector types"]
    F --> G["★ RVV → emitc lowering"]
    G --> H["★ Nexora C emitter"]
    H --> I["portable C + RVV intrinsics"]
    I --> J["Clang 20 / GCC 13"]
    J --> K["RISC-V binary"]
    F -.->|provenance| L["★ evidence engine"]
    G -.->|line map| L
    H -.->|C lines| L
    L --> M["evidence.json"]
    style F fill:#6366f1,color:#fff
    style G fill:#6366f1,color:#fff
    style H fill:#6366f1,color:#fff
    style L fill:#f59e0b,color:#fff
    style M fill:#10b981,color:#fff
```

★ = built by us. Everything else is existing infrastructure we stand on.

**Why we emit C rather than assembly.** The output is human-readable, auditable
C — a requirement for defence and medical certification, where a black-box
binary is not reviewable. It also means any RISC-V GCC or Clang can compile it:
no vendor lock-in.

**Why we own the C emitter.** `mlir-translate` renames every value to
`v1, v2, v3` and emits no location information, so it structurally cannot
produce the op → C-line mapping that DO-178C Level A requires. Since that
mapping *is* the product, we can't outsource the step that creates it. It also
removes the WSL dependency — the pipeline runs natively on Windows.

---

## What's built

```
nexora-compiler/nexora/
├── dialects/
│   ├── rvv.py         # RVV dialect — 24 ops, 8 vector types, SEW/LMUL legality
│   └── gemmini.py     # Gemmini systolic array — 10 ops, 3 address spaces
└── ir/
    └── provenance.py  # stable IDs + roles; completeness/uniqueness/determinism
```

The **RVV dialect** models the RISC-V Vector *C intrinsic API*
(`vfloat32m1_t`, `__riscv_vfmacc_vf_f32m1`) rather than assembly, across
FP32 / FP16 / INT8 / INT16 / INT32 — including the full quantized pipeline
(widening MAC → narrowing clip). It encodes the RVV spec's SEW/LMUL ≤ ELEN
constraint, so illegal configurations like `e64mf8` are rejected at
verification instead of producing C that won't compile.

Every operation round-trips: **print → parse → print**, byte-identical, with a
coverage test that fails if an op is added without a round-trip case.

---

## Documentation

| Document | What's in it |
|:---|:---|
| [`implementation_plan.md`](implementation_plan.md) | Strategy, competitive analysis, IP and business model |
| [`ROADMAP.md`](ROADMAP.md) | The 10-week execution plan with go/no-go gates |
| [`tracker.md`](tracker.md) | Live status, decisions, defects found, known limitations |
| [`setup_wsl.md`](setup_wsl.md) | Environment setup + verified capability matrix |
| [`SYLLABUS.md`](SYLLABUS.md) | Learning path — and what you can safely skip |
| [`docs/superpowers/specs/`](docs/superpowers/specs/) | Design specs |

---

## Why RISC-V, why India

RISC-V is an open ISA — no licensing encumbrance, no geopolitical
vulnerability. India has backed it through the
[DIR-V programme](https://dirv.iitm.ac.in/), producing indigenous silicon:
SHAKTI (IIT Madras), VEGA (C-DAC), THEJAS64 (fabricated at SCL Chandigarh).

Every one of those chips needs a compiler. None of them has a certification
path. Meanwhile
[CEMILAC](https://drdo.gov.in/drdo/en/offerings/schemes-and-services/certification-services)
requires certification of **every** software component in an Indian military
airborne platform.

That intersection — indigenous open silicon, and a mandatory certification
requirement with no tooling to satisfy it — is where Nexora is aimed.

---

## Prior art

We build on and differentiate from real work. Nexora is not the fastest RVV
compiler and does not try to be — [IREE's RISC-V microkernels](https://arxiv.org/html/2508.14899)
own that ground. We compete on evidence.

| Work | Relationship |
|:---|:---|
| [Lei, Martínez, Castelló — CGO '25](https://arxiv.org/abs/2603.17800) | RVV codegen via xDSL — our lowering foundation |
| [IREE RISC-V microkernels](https://arxiv.org/html/2508.14899) | Performance incumbent — why we don't compete on throughput |
| [QEBVerif — CAV '23](https://arxiv.org/pdf/2212.02781) | Quantization error bounds, but network-level, not code-level |
| [MultiVic](https://www.arxiv.org/pdf/2511.05321) | Time-predictable RISC-V NN inference — solves it in *hardware* |
| [Peccia et al.](https://arxiv.org/pdf/2507.01457) | TVM autotuning for RVV |

---

## Licensing

Open-core. This repository — dialects, code generator, lowering passes and
runtime — is **MIT** and stays that way. The evidence engine (WCET analysis,
error bounds, dossier generation) is developed commercially in a separate
repository.

The reasoning: code generation is commoditized — IREE and TVM give it away. The
certification layer is the part with the margin, and open infrastructure is what
an ecosystem play like DIR-V actually needs.

---

<div align="center">

**Nexora Labs** · Panaji, Goa

*Built with [xDSL](https://github.com/xdslproject/xdsl) and [MLIR](https://mlir.llvm.org/)*

</div>
