# Nexora Labs — Project Tracker

> **Last Updated**: 2026-07-21
> **Current Phase**: Phase 2 — Complete ✅ (93/93 tests passing)
> **Project**: Edge AI Compiler Stack for RISC-V targets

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
| Licensing model | Source-available with dual license (community visibility + enterprise license) | 2026-07-21 |

---

## Phase Status

| Phase | Description | Status | Notes |
|:---|:---|:---|:---|
| **Phase 1** | Environment & Foundation | ✅ Complete | pyproject.toml, requirements.txt, package structure |
| **Phase 2** | Custom RVV + Gemmini Dialects | ✅ Complete | 22 RVV ops, 10 Gemmini ops, 93 tests passing |
| Phase 3 | GEMM Micro-Kernel Generator | ⬜ Not Started | |
| Phase 4 | PyTorch/ONNX Model Frontend | ⬜ Not Started | |
| Phase 5 | Graph Optimization & Quantization | ⬜ Not Started | |
| Phase 6 | Nexora Runtime | ⬜ Not Started | |
| Phase 7 | SDK & Performance Analyzer | ⬜ Not Started | |
| Phase 8 | E2E Pipeline & Benchmarking | ⬜ Not Started | |
| Phase 9 | FPGA Prototyping | ⬜ Not Started | Long-term |
| Phase 10 | Custom NPU / ASIC | ⬜ Not Started | Long-term |

---

## What's Built — File Inventory

### Phase 1 Deliverables ✅

| File | Purpose | Lines | Quality |
|:---|:---|:---|:---|
| `nexora-compiler/pyproject.toml` | Build config, dependencies (xDSL ≥0.24.0) | 48 | ✅ Production |
| `nexora-compiler/requirements.txt` | Pip dependencies | 8 | ✅ Production |
| `nexora-compiler/nexora/__init__.py` | Package metadata | 10 | ✅ Production |
| `nexora-compiler/nexora/dialects/__init__.py` | Dialects package | 8 | ✅ Production |
| `nexora-compiler/nexora/dialects/rvv.py` | RVV dialect (FP32 ops) | 362 | ✅ Production |
| `nexora-compiler/tests/__init__.py` | Tests package | 4 | ✅ Production |
| `nexora-compiler/tests/test_rvv_dialect.py` | RVV dialect tests (15+ cases) | 305 | ✅ Production |

### Phase 2 Deliverables ✅

| File | Purpose | Lines | Quality |
|:---|:---|:---|:---|
| `nexora-compiler/nexora/dialects/rvv.py` | RVV dialect (FP32+FP16+INT8+INT16+INT32, 22 ops, 8 types) | ~900 | ✅ Production |
| `nexora-compiler/nexora/dialects/gemmini.py` | Gemmini systolic array dialect (10 ops, 2 types, HW config) | ~530 | ✅ Production |
| `nexora-compiler/nexora/dialects/__init__.py` | Updated package docstring | 13 | ✅ Production |
| `nexora-compiler/tests/test_rvv_dialect.py` | RVV tests (52 test cases across all precisions) | ~680 | ✅ Production |
| `nexora-compiler/tests/test_gemmini_dialect.py` | Gemmini tests (41 test cases incl. E2E patterns) | ~530 | ✅ Production |

---

## Architecture Notes

- **Framework**: xDSL (Python-native MLIR framework)
- **Pipeline**: PyTorch → torch-mlir → linalg → scf+arith+memref → custom RVV/Gemmini dialects → emitc → C code
- **Output**: Human-readable C with RVV intrinsics (auditable, certifiable)
- **Cross-compiler**: riscv64-unknown-linux-gnu-gcc with `-march=rv64gcv`
- **Simulation**: QEMU with RVV support (until real hardware in Phase 4)

---

## Tech Stack

| Component | Technology | Version |
|:---|:---|:---|
| Compiler framework | xDSL | ≥ 0.24.0 |
| IR infrastructure | MLIR (via xDSL) | — |
| Language | Python | ≥ 3.10 |
| Build system | Hatchling | — |
| Testing | pytest | ≥ 7.0 |
| Type checking | Pyright | ≥ 1.1.350 |
| Dev environment | Windows + WSL2 (Ubuntu) | — |
