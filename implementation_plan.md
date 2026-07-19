# Nexora Labs Compiler Stack — Implementation Plan

Building the **Nexora Compiler**: a full-stack MLIR/xDSL compiler pipeline that lowers PyTorch neural networks into optimized **RISC-V Vector (RVV) C micro-kernels** for edge AI inference, paired with the **Nexora Runtime**, **Nexora SDK**, and **Performance Analyzer**.

---

## Background & Motivation

Nexora Labs is a software-first Edge AI compute infrastructure company. Our **compiler stack is the primary commercial product** — it bridges high-level ML frameworks (PyTorch, ONNX) to optimized bare-metal code for RISC-V edge targets. This is the CUDA-equivalent for the open RISC-V ecosystem: the software layer that makes edge hardware useful.

The key insight from recent research (CGO '25 paper by Giner et al.) is that **xDSL can bridge the missing MLIR lowering stages** for RVV code generation, producing micro-kernels that outperform OpenBLAS by 10–140% depending on workload and hardware.

Custom silicon (Gemmini NPU) is a long-term evolution (Phase 9+), not the initial product. The compiler is built from day one to understand systolic array architectures, so that when hardware ships, software-hardware co-optimization is already mature.

---

## User Review Required

> [!IMPORTANT]
> **Hardware Target Decision**: The compiler can target different RISC-V vector lengths (VLEN). The two most practical targets for initial development are:
> - **128-bit VLEN** (K230 SoC / C908 core — widely available, ~₹3,000)
> - **256-bit VLEN** (BananaPi F3 / SpaceMiT K1 — better performance, ~₹5,000)
> 
> We should acquire at least one board for real hardware testing. Until then, **QEMU with RVV support** will be our simulator.

> [!WARNING]
> **Development OS**: xDSL, MLIR, and the RISC-V toolchain work best on Linux. Since you're on Windows, we'll need **WSL2 (Ubuntu)** as our primary development environment. All code will be written to work in WSL2, but the Python components of xDSL work natively on Windows too for initial prototyping.

---

## Open Questions

1. **Which neural network architectures should we prioritize for the first release?**
   - CNNs for side-scan sonar anomaly detection (smaller models, Conv2D heavy)
   - YOLO-style object detection for optical camera feeds
   - Transformer/BERT-style models for acoustic signal processing
   - All of the above in a phased approach?

2. **Do you want to acquire a RISC-V development board (K230 or BananaPi F3)?** This is strongly recommended for Phase 4+ to validate real performance numbers.

3. **Precision targets**: Should we start with FP32 (simpler) and add INT8/FP16 quantized inference later, or tackle quantization from the beginning?

4. **Gemmini hardware parameters**: For the long-term NPU co-design target, what systolic array dimensions should we model? (e.g., 8×8, 16×16, 32×32 PEs). This affects micro-kernel tile sizes even in the software-only phases.

5. **Licensing model**: Should the Nexora Compiler community edition be fully open-source (Apache 2.0 / MIT) with enterprise features gated, or source-available with a commercial license?

---

## Architecture Overview

The complete Nexora Compiler pipeline has **6 layers**, progressively lowering from ML frameworks to bare-metal C:

```mermaid
graph TD
    A["🧠 PyTorch / ONNX Model"] --> B["torch-mlir / onnx-mlir Frontend"]
    B --> C["MLIR: torch → linalg on tensors"]
    C --> D["Graph Optimizer: fusion, folding, layout"]
    D --> E["MLIR: linalg → scf + arith + memref"]
    E --> F["xDSL: Custom RVV Dialect + Gemmini Dialect"]
    F --> G["xDSL: Lowering Passes → emitc"]
    G --> H["mlir-translate → Portable C Code"]
    H --> I["C Code with RVV Intrinsics"]
    I --> J["RISC-V GCC/Clang Cross-Compiler"]
    J --> K["🔧 Binary for RISC-V Board / FPGA / QEMU"]
    
    style A fill:#667eea,color:#fff
    style D fill:#f6ad55,color:#fff
    style F fill:#f093fb,color:#fff
    style I fill:#4fd1c5,color:#fff
    style K fill:#fc8181,color:#fff
```

### The Nexora Product Suite

```mermaid
graph LR
    subgraph "Nexora Product Suite"
        NC["🔧 Nexora Compiler<br/>MLIR/xDSL Pipeline"]
        NR["⚡ Nexora Runtime<br/>Edge Inference Engine"]
        NS["📦 Nexora SDK<br/>Developer Tools"]
        NP["📊 Performance Analyzer<br/>Profiling & Optimization"]
    end
    
    NC --> NR
    NC --> NP
    NR --> NS
    NP --> NS
    
    style NC fill:#667eea,color:#fff
    style NR fill:#48bb78,color:#fff
    style NS fill:#ed8936,color:#fff
    style NP fill:#9f7aea,color:#fff
```

### What We Build vs. What We Use

| Component | Build or Use? | Technology |
|:---|:---|:---|
| Model Frontend | **USE** existing | `torch-mlir`, `onnx-mlir` |
| Graph Optimizer | **BUILD** ⭐ | xDSL passes (fusion, folding, layout) |
| High-level MLIR lowering | **USE** existing | MLIR `linalg` → `scf` passes |
| Custom RVV Dialect | **BUILD** ⭐ | xDSL Python (core IP) |
| Custom Gemmini Dialect | **BUILD** ⭐ | xDSL Python (core IP) |
| Lowering Passes (RVV→emitc) | **BUILD** ⭐ | xDSL `RewritePattern` (core IP) |
| Tiling/Strip-mining Optimizer | **BUILD** ⭐ | xDSL transforms (core IP) |
| Quantization Engine | **BUILD** ⭐ | xDSL transforms + calibration (core IP) |
| C Code Emission | **USE** existing | `mlir-translate` (emitc→C) |
| Cross-compilation | **USE** existing | `riscv64-unknown-linux-gnu-gcc` |
| Nexora Runtime | **BUILD** ⭐ | C/C++ lightweight inference engine |
| Nexora SDK | **BUILD** ⭐ | Python API + CLI + target profiles |
| Performance Analyzer | **BUILD** ⭐ | Python profiling + visualization |
| Hardware Simulation | **USE** existing | Chipyard + Verilator / QEMU |

> The ⭐ items are our **core proprietary IP** — the Nexora product suite.

---

## Proposed Changes — Phased Implementation

### Phase 1: Development Environment & Foundation

**Goal**: Get a working xDSL + RISC-V development environment running.

#### [NEW] `d:\Varuna ai\setup_wsl.md`
Documentation for setting up the WSL2 development environment with all prerequisites.

#### [NEW] `d:\Varuna ai\nexora-compiler\requirements.txt`
Python dependencies for the compiler project:
- `xdsl[riscv]` — Core compiler framework with RISC-V support
- `torch-mlir` — PyTorch → MLIR frontend (installed separately via nightly wheels)
- `pytest` — Testing framework
- `numpy` — Numerical utilities for test generation

#### [NEW] `d:\Varuna ai\nexora-compiler\pyproject.toml`
Project configuration with Pyright type checking and build metadata.

**Key Setup Steps:**
```bash
# 1. Install xDSL with RISC-V support
pip install xdsl[riscv]

# 2. Install RISC-V cross-compilation toolchain (in WSL2)
sudo apt install gcc-riscv64-unknown-elf qemu-user qemu-system-riscv64

# 3. Install MLIR/LLVM tools (for mlir-translate)
# Either build LLVM 22.0 from source or use pre-built binaries

# 4. Verify xDSL installation
python -c "from xdsl.dialects import arith, scf, memref; print('xDSL ready!')"
```

---

### Phase 2: Custom RVV Dialect in xDSL

**Goal**: Define the custom MLIR dialect that represents RISC-V Vector operations as first-class IR operations.

#### [NEW] `d:\Varuna ai\nexora-compiler\nexora\dialects\rvv.py`

The custom RVV dialect defining hardware operations as xDSL `IRDLOperation` subclasses. This is **core IP** — it models every RVV intrinsic we need:

```python
from xdsl.ir import Operation
from xdsl.irdl import IRDLOperation, irdl_op_definition, operand_def, result_def

# Custom RVV types
class RVVFloat32M1Type:
    """Maps to vfloat32m1_t in C — a single vector register group"""
    pass

@irdl_op_definition
class VsetVliOp(IRDLOperation):
    """vsetvli — Set vector length dynamically"""
    name = "rvv.vsetvli"
    avl = operand_def(IndexType)      # Application vector length
    result = result_def(IndexType)     # Actual vector length granted

@irdl_op_definition  
class Vle32Op(IRDLOperation):
    """vle32.v — Vector load 32-bit elements"""
    name = "rvv.vle32_v_f32m1"
    memref = operand_def(MemRefType)
    offset = operand_def(IndexType)
    vl = operand_def(IndexType)
    result = result_def(RVVFloat32M1Type)

@irdl_op_definition
class VfmaccVfF32M1Op(IRDLOperation):
    """vfmacc.vf — Vector fused multiply-accumulate (vector * scalar → accumulator)"""
    name = "rvv.vfmacc_vf_f32m1"
    vd = operand_def(RVVFloat32M1Type)     # Accumulator
    memref = operand_def(MemRefType)        # Memory for scalar
    offset = operand_def(IndexType)         # Scalar offset
    vs = operand_def(RVVFloat32M1Type)      # Source vector
    avl = operand_def(IndexType)            # Vector length
    result = result_def(RVVFloat32M1Type)   # Updated accumulator
```

#### [NEW] `d:\Varuna ai\nexora-compiler\nexora\dialects\gemmini.py`

Custom dialect for Gemmini systolic array operations (scratchpad management, dataflow configuration, DMA commands). Built from Phase 2 so the compiler architecture supports hardware co-design from day one, even though FPGA/ASIC deployment comes later:

```python
@irdl_op_definition
class GemminiConfigOp(IRDLOperation):
    """Configure the Gemmini accelerator dataflow mode"""
    name = "gemmini.config"
    dataflow = operand_def(...)  # OS or WS
    # tile dimensions, precision, etc.

@irdl_op_definition
class GemminiMvinOp(IRDLOperation):
    """Move data from DRAM into Gemmini scratchpad"""
    name = "gemmini.mvin"
    
@irdl_op_definition
class GemminiComputeOp(IRDLOperation):
    """Execute matrix multiply on the systolic array"""
    name = "gemmini.compute"
```

---

### Phase 3: GEMM Micro-Kernel Generator

**Goal**: Build the pipeline that generates optimized GEMM micro-kernels as portable C code with RVV intrinsics. This directly follows the CGO '25 paper approach, extended for the Nexora product.

#### [NEW] `d:\Varuna ai\nexora-compiler\nexora\generators\microkernel.py`

The micro-kernel IR builder — constructs the MLIR IR for any `mr × nr` tile configuration:

```python
class MicroKernelGenerator:
    """
    Generates GEMM micro-kernels for arbitrary mr×nr tile sizes.
    
    For a given (mr, nr, dtype, vlen), generates:
    1. Vector loads from Ac buffer (vle32.v)
    2. nr × FMA operations (vfmacc.vf) 
    3. SSA loop-carried accumulator management
    4. Vector stores back to C matrix (vse32.v)
    """
    
    def __init__(self, mr: int, nr: int, dtype: str = "f32", vlen: int = 256):
        self.mr = mr
        self.nr = nr
        self.dtype = dtype
        self.vlen = vlen
        self.elements_per_vreg = vlen // 32  # for FP32
    
    def generate_l6_loop(self) -> Module:
        """Generate the innermost L6 loop of the GEMM micro-kernel"""
        # Build IR using xDSL API
        # ... scf.for loop with RVV operations inside
        pass
    
    def generate_full_microkernel(self) -> Module:
        """Generate complete micro-kernel including Cr load/store"""
        pass
    
    def generate_all_edge_cases(self) -> List[Module]:
        """Generate all micro-kernels from 1×1 to mr×nr for tail handling"""
        pass
```

#### [NEW] `d:\Varuna ai\nexora-compiler\nexora\transforms\rvv_to_emitc.py`

The critical lowering pass — translates our custom RVV dialect operations into `emitc` nodes:

```python
class ConvertRVV_vfmacc_ToEmitC(RewritePattern):
    """Lower rvv.vfmacc_vf_f32m1 → emitc.call_opaque('__riscv_vfmacc_vf_f32m1')"""
    
    @op_type_rewrite_pattern
    def match_and_rewrite(self, op: VfmaccVfF32M1Op, rewriter: PatternRewriter):
        vector_type = emitc.EmitC_OpaqueType(StringAttr("vfloat32m1_t"))
        call_op = emitc.EmitC_CallOpaqueOp(
            callee="__riscv_vfmacc_vf_f32m1",
            call_args=[op.vd, load_op.result, op.vs, op.avl],
            result_types=[vector_type],
        )
        rewriter.replace_op(op, call_op)
```

#### [NEW] `d:\Varuna ai\nexora-compiler\nexora\transforms\memref_to_emitc.py`

Lowers MLIR `memref` (multi-dimensional arrays) to C pointers:

```python
class MemRefToEmitCPass:
    """Convert memref<-1xf32> → emitc.ptr<f32> (flat C pointers)"""
    pass
```

#### [NEW] `d:\Varuna ai\nexora-compiler\nexora\transforms\scf_to_emitc.py`

Converts SSA-form structured control flow to imperative C loops:

```python
class SCFToEmitCPass:
    """Convert scf.for with iter_args → emitc.for with mutable variables"""
    pass
```

#### [NEW] `d:\Varuna ai\nexora-compiler\nexora\pipeline\microkernel_pipeline.py`

Orchestrates the full micro-kernel generation pipeline:

```python
class MicroKernelPipeline:
    """
    Complete pipeline: Config → IR Generation → Lowering → C Emission
    
    Usage:
        pipeline = MicroKernelPipeline(mr=8, nr=4, dtype="f32", vlen=256)
        c_code = pipeline.run()
        # Returns optimized C code with __riscv_vfmacc_vf_f32m1 intrinsics
    """
    
    def run(self) -> str:
        # Stage 1: Generate micro-kernel IR
        module = self.generator.generate_full_microkernel()
        
        # Stage 2: Apply lowering passes
        self.apply_pass(MemRefToEmitCPass())
        self.apply_pass(SCFToEmitCPass())
        self.apply_pass(RVVToEmitCPass())
        
        # Stage 3: Emit C via mlir-translate
        return self.emit_c(module)
```

---

### Phase 4: PyTorch/ONNX Model Ingestion Frontend

**Goal**: Accept PyTorch models and automatically decompose them into the GEMM operations our micro-kernel generator can handle.

#### [NEW] `d:\Varuna ai\nexora-compiler\nexora\frontend\torch_ingest.py`

```python
class TorchModelIngester:
    """
    Import PyTorch models → MLIR linalg-on-tensors representation
    
    Uses torch-mlir to:
    1. Trace the PyTorch model with example inputs
    2. Lower to linalg dialect (tensor operations)
    3. Extract GEMM dimensions for each layer
    """
    
    def ingest(self, model: torch.nn.Module, example_input: torch.Tensor) -> MLIRModule:
        mlir_module = torch_mlir.compile(model, example_input, output_type="linalg-on-tensors")
        return mlir_module
    
    def extract_gemm_shapes(self, mlir_module) -> List[GEMMShape]:
        """Walk the IR and extract all matrix multiplication dimensions"""
        pass
```

#### [NEW] `d:\Varuna ai\nexora-compiler\nexora\frontend\onnx_ingest.py`

Alternative ONNX ingestion path for models exported from other frameworks.

---

### Phase 5: Graph Optimization & Quantization Engine

**Goal**: Add graph-level optimizations and quantization support that distinguish the Nexora Compiler from basic code generation.

#### [NEW] `d:\Varuna ai\nexora-compiler\nexora\optimizations\graph_optimizer.py`

Graph-level transformations applied before hardware-specific lowering:

```python
class NexoraGraphOptimizer:
    """
    High-level neural network graph optimizations:
    1. Operator fusion (Conv2D + BatchNorm + ReLU → single fused kernel)
    2. Constant folding (pre-compute static tensor operations)
    3. Dead code elimination
    4. Layout transformation (NCHW → NHWC for better memory access patterns)
    5. Common sub-expression elimination
    """
    pass
```

#### [NEW] `d:\Varuna ai\nexora-compiler\nexora\optimizations\tiling.py`

Hardware-aware tiling strategy:

```python
class HardwareAwareTiling:
    """
    Select optimal (mr, nr) micro-kernel dimensions based on:
    1. Target VLEN (128/256/512 bits)
    2. Available vector registers (32 × VLEN bits)
    3. L1/L2 cache sizes on the target
    4. Layer-specific matrix shapes from the neural network
    
    For Gemmini-aware mode (FPGA/NPU targets):
        - Match tile dimensions to systolic array (tileRows × tileCols)
        - Weight-Stationary: pre-load CNN weights, stream activations
        - Output-Stationary: accumulate partial sums in place
    
    For RVV-only mode (commodity RISC-V boards):
        - Optimize for vector register utilization
        - Strip-mine matrices to maximize FMA throughput
    """
    pass
```

#### [NEW] `d:\Varuna ai\nexora-compiler\nexora\optimizations\quantization.py`

INT8/FP16 quantization support for extreme power efficiency:

```python
class NexoraQuantizationEngine:
    """
    Post-training quantization pipeline:
    1. Calibration: Run representative data through the model to collect activation ranges
    2. Scale computation: Determine per-tensor or per-channel quantization parameters
    3. IR transformation: Replace FP32 ops with INT8/FP16 equivalents
    4. RVV intrinsic mapping: Generate quantized RVV instructions (e.g., vmacc for INT8)
    
    Supports:
    - Dynamic quantization (weights quantized, activations remain FP32)
    - Static quantization (both weights and activations quantized)
    - Mixed precision (different layers use different precisions based on sensitivity)
    """
    pass
```

#### [NEW] `d:\Varuna ai\nexora-compiler\nexora\optimizations\fusion.py`

Layer fusion optimizations — merge adjacent operations into single fused kernels.

---

### Phase 6: Nexora Runtime

**Goal**: Build a lightweight inference runtime engine for resource-constrained edge devices.

#### [NEW] `d:\Varuna ai\nexora-compiler\nexora\runtime\engine.py`

Runtime orchestration for model execution on edge devices:

```python
class NexoraRuntime:
    """
    Lightweight edge inference runtime.
    
    Features:
    - Static memory planning (zero dynamic allocation)
    - Deterministic execution scheduling
    - Hardware Abstraction Layer (HAL) for RISC-V CPU / FPGA / NPU targets
    - Multi-model orchestration with priority scheduling
    - Power-aware execution modes
    
    Target footprint: < 512KB ROM, < 256KB RAM
    """
    
    def load_model(self, compiled_model_path: str) -> ModelHandle:
        """Load a Nexora-compiled model artifact"""
        pass
    
    def run_inference(self, handle: ModelHandle, input_data) -> OutputTensors:
        """Execute inference with deterministic scheduling"""
        pass
```

#### [NEW] `d:\Varuna ai\nexora-compiler\nexora\runtime\memory_planner.py`

Optimal tensor memory allocation using liveness analysis:

```python
class MemoryPlanner:
    """
    Static memory planning for edge inference.
    
    Analyzes tensor lifetimes across the model execution graph and
    computes an optimal memory allocation plan that minimizes peak
    RAM usage. Critical for devices with KB-scale SRAM.
    """
    pass
```

#### [NEW] `d:\Varuna ai\nexora-compiler\nexora\runtime\hal.py`

Hardware Abstraction Layer for target-agnostic deployment:

```python
class HardwareAbstractionLayer:
    """
    Unified API across:
    - RISC-V CPUs with RVV (K230, SpaceMiT K1, SiFive boards)
    - FPGAs with Gemmini soft cores (Xilinx, Intel/Altera)
    - Future Nexora NPU ASIC
    
    Provides: memory management, DMA control, accelerator dispatch,
    power state management, timing/profiling hooks.
    """
    pass
```

---

### Phase 7: Nexora SDK & Performance Analyzer

**Goal**: Package the compiler and runtime into a developer-facing product.

#### [NEW] `d:\Varuna ai\nexora-compiler\nexora\sdk\compiler_api.py`

Simple Python API for the compiler:

```python
class NexoraCompilerAPI:
    """
    High-level Python API for the Nexora Compiler.
    
    Usage:
        from nexora.sdk import NexoraCompilerAPI
        
        compiler = NexoraCompilerAPI(
            target="spacemit-k1",  # Hardware target profile
            precision="int8",      # Quantization mode
            optimize="max_perf",   # Optimization strategy
        )
        
        artifacts = compiler.compile("model.onnx")
        artifacts.save("./deploy/")
        # Output: optimized C code, runtime config, deployment manifest
    """
    pass
```

#### [NEW] `d:\Varuna ai\nexora-compiler\nexora\sdk\target_profiles.py`

Pre-configured hardware target profiles:

```python
TARGETS = {
    "kendryte-k230": TargetProfile(
        vlen=128, cores=1, cache_l1=32768,
        isa="rv64gcv", description="Kendryte K230 / C908 core"
    ),
    "spacemit-k1": TargetProfile(
        vlen=256, cores=8, cache_l1=32768,
        isa="rv64gcv", description="SpaceMiT K1 / BananaPi F3"
    ),
    "sifive-u74": TargetProfile(
        vlen=0, cores=4, cache_l1=32768,
        isa="rv64gc", description="SiFive U74 (no RVV)"
    ),
    "nexora-fpga-gemmini": TargetProfile(
        vlen=256, cores=1, cache_l1=16384,
        gemmini=GemminiConfig(mesh=16, tile=16, dataflow="WS"),
        isa="rv64gcv", description="Gemmini on Xilinx FPGA"
    ),
}
```

#### [NEW] `d:\Varuna ai\nexora-compiler\nexora\analyzer\profiler.py`

Performance profiling and analysis:

```python
class NexoraProfiler:
    """
    Performance Analyzer for compiled models.
    
    Provides:
    - Layer-by-layer compute utilization analysis
    - Memory bandwidth usage estimation
    - Power consumption estimation per inference
    - Bottleneck identification (memory-bound vs compute-bound)
    - Roofline model visualization
    - Hardware utilization heatmaps (for Gemmini targets)
    """
    pass
```

---

### Phase 8: End-to-End Pipeline & Benchmarking

**Goal**: Wire everything together and produce verifiable results.

#### [NEW] `d:\Varuna ai\nexora-compiler\nexora\pipeline\e2e_pipeline.py`

```python
class NexoraCompiler:
    """
    The complete Nexora Edge AI Compiler.
    
    Input:  PyTorch/ONNX model + target hardware config
    Output: Optimized C code with RVV intrinsics + runtime artifacts,
            ready for cross-compilation and deployment
    
    Usage:
        compiler = NexoraCompiler(
            target=TargetConfig(vlen=256, array_dim=16, dataflow="WS"),
        )
        artifacts = compiler.compile(model, example_input)
        # artifacts.c_files — optimized C code
        # artifacts.runtime_config — memory plan, scheduling config
        # artifacts.profile — performance analysis report
    """
```

#### [NEW] `d:\Varuna ai\nexora-compiler\benchmarks\`

Benchmark suite comparing our generated kernels against OpenBLAS on:
- Square matrix GEMM (standard benchmark)
- BERT-Large layer shapes (transformer workload)
- Sonar CNN layer shapes (domain-specific — marine robotics vertical)
- YOLOv8 layer shapes (object detection — drone/defense vertical)

---

### Phase 9: FPGA Prototyping & Hardware Co-Design (Future)

**Goal**: Deploy Nexora-optimized Gemmini configurations on FPGAs for real-world validation.

- Generate Gemmini systolic array RTL via Chipyard/Chisel
- Deploy on Xilinx or Intel FPGAs with RISC-V soft cores
- Compiler generates code targeting Gemmini scratchpads and DMA
- Sea trials with NIO/defense partners using FPGA-based inference

### Phase 10: Custom NPU / ASIC Development (Long-Term)

**Goal**: Tape-out the Nexora NPU — custom RISC-V SoC co-designed with our compiler.

- Target: sub-10W, 50+ TOPS (INT8), SiMa.ai Modalix benchmark
- Fabrication via ISM 2.0 incentives or TSMC/GF shuttle runs
- Software-hardware co-design advantage: compiler has optimized for this architecture for 3+ years before first silicon

---

## Project Structure

```
d:\Varuna ai\nexora-compiler\
├── pyproject.toml
├── requirements.txt
├── README.md
│
├── nexora/
│   ├── __init__.py
│   │
│   ├── dialects/              # Custom MLIR dialects (CORE IP)
│   │   ├── __init__.py
│   │   ├── rvv.py             # RISC-V Vector extension dialect
│   │   └── gemmini.py         # Gemmini systolic array dialect
│   │
│   ├── transforms/            # Lowering passes (CORE IP)
│   │   ├── __init__.py
│   │   ├── rvv_to_emitc.py    # RVV ops → emitc C intrinsics
│   │   ├── memref_to_emitc.py # Memory references → C pointers
│   │   ├── scf_to_emitc.py    # SSA loops → imperative C loops
│   │   └── arith_to_emitc.py  # Arithmetic ops → C operators
│   │
│   ├── generators/            # Code generators
│   │   ├── __init__.py
│   │   ├── microkernel.py     # GEMM micro-kernel IR builder
│   │   └── testbench.py       # Auto-generate C test harnesses
│   │
│   ├── frontend/              # Model ingestion
│   │   ├── __init__.py
│   │   ├── torch_ingest.py    # PyTorch → MLIR
│   │   └── onnx_ingest.py     # ONNX → MLIR
│   │
│   ├── optimizations/         # Graph & hardware optimizations (CORE IP)
│   │   ├── __init__.py
│   │   ├── graph_optimizer.py # Graph-level transformations
│   │   ├── tiling.py          # Hardware-aware tiling
│   │   ├── fusion.py          # Layer fusion
│   │   └── quantization.py    # INT8/FP16 quantization engine
│   │
│   ├── runtime/               # Nexora Runtime (CORE IP)
│   │   ├── __init__.py
│   │   ├── engine.py          # Inference engine
│   │   ├── memory_planner.py  # Static memory allocation
│   │   └── hal.py             # Hardware Abstraction Layer
│   │
│   ├── sdk/                   # Nexora SDK (CORE IP)
│   │   ├── __init__.py
│   │   ├── compiler_api.py    # High-level Python API
│   │   └── target_profiles.py # Hardware target configurations
│   │
│   ├── analyzer/              # Performance Analyzer (CORE IP)
│   │   ├── __init__.py
│   │   └── profiler.py        # Profiling & bottleneck analysis
│   │
│   └── pipeline/              # Pipeline orchestration
│       ├── __init__.py
│       ├── microkernel_pipeline.py  # Micro-kernel generation
│       └── e2e_pipeline.py          # Full model compilation
│
├── tests/
│   ├── test_rvv_dialect.py
│   ├── test_microkernel_gen.py
│   ├── test_lowering_passes.py
│   ├── test_graph_optimizer.py
│   ├── test_quantization.py
│   ├── test_runtime.py
│   └── test_e2e.py
│
├── benchmarks/
│   ├── bench_gemm_square.py
│   ├── bench_bert_layers.py
│   ├── bench_sonar_cnn.py
│   └── bench_yolo_layers.py
│
├── examples/
│   ├── simple_gemm.py          # Generate a simple GEMM micro-kernel
│   ├── sonar_cnn.py            # Compile a sonar classification CNN
│   ├── yolo_detection.py       # Compile YOLOv8 for drone target detection
│   └── bert_inference.py       # Compile BERT-Large layers
│
└── generated/                  # Output directory for generated C code
    ├── kernels/
    ├── runtime_artifacts/
    └── testbenches/
```

---

## Implementation Timeline

| Phase | Duration | Deliverable |
|:---|:---|:---|
| **Phase 1**: Environment Setup | 1 week | Working xDSL + RISC-V toolchain on WSL2 |
| **Phase 2**: RVV + Gemmini Dialects | 2 weeks | Custom dialects with all ops defined |
| **Phase 3**: Micro-Kernel Generator | 3 weeks | Generate GEMM C code that compiles & runs on QEMU |
| **Phase 4**: Model Frontend | 2 weeks | Import PyTorch/ONNX models, extract GEMM shapes |
| **Phase 5**: Graph Optimization & Quantization | 3 weeks | Operator fusion, tiling, INT8 support |
| **Phase 6**: Nexora Runtime | 3 weeks | Lightweight inference engine with static scheduling |
| **Phase 7**: SDK & Performance Analyzer | 2 weeks | Python API, target profiles, profiling tools |
| **Phase 8**: E2E Pipeline & Benchmarking | 2 weeks | Full pipeline with perf comparison vs OpenBLAS |
| **Phase 9**: FPGA Prototyping | 8 weeks | Gemmini on FPGA with Nexora-compiled inference |
| **Phase 10**: Custom NPU | 12+ months | ASIC tape-out preparation |

**Phases 1–8: ~18 weeks** to a working product that can demonstrate compiler-generated code outperforming generic libraries, with a complete SDK for early customers.

**Phases 9–10**: Long-term hardware evolution, gated by market demand and funding.

---

## Verification Plan

### Automated Tests

```bash
# Unit tests for dialect definitions
pytest tests/test_rvv_dialect.py -v

# Test micro-kernel generation produces valid MLIR IR
pytest tests/test_microkernel_gen.py -v

# Test lowering passes produce valid emitc
pytest tests/test_lowering_passes.py -v

# Test graph optimizer (fusion, folding, layout)
pytest tests/test_graph_optimizer.py -v

# Test quantization engine
pytest tests/test_quantization.py -v

# Test runtime engine
pytest tests/test_runtime.py -v

# End-to-end: PyTorch model → C code → compile → run on QEMU
pytest tests/test_e2e.py -v
```

### Manual Verification

1. **QEMU Functional Testing**: Run generated C code on `qemu-riscv64` with RVV support to verify numerical correctness against NumPy reference implementations
2. **Performance Benchmarking**: Compare GFLOPS of generated micro-kernels against OpenBLAS on real RISC-V hardware (K230 or BananaPi F3)
3. **Neural Network Accuracy**: Verify that compiled CNN models produce identical inference results to PyTorch reference (bit-exact for FP32, within tolerance for quantized)
4. **Runtime Validation**: Verify deterministic execution, memory footprint, and power consumption on target hardware

### Key Validation Criteria

- [ ] Generated C code compiles with `riscv64-unknown-linux-gnu-gcc -march=rv64gcv`
- [ ] Generated micro-kernels produce numerically correct GEMM results
- [ ] Performance meets or exceeds OpenBLAS baseline on target hardware
- [ ] Full PyTorch model can be compiled end-to-end without manual intervention
- [ ] Runtime footprint meets < 512KB ROM, < 256KB RAM target
- [ ] Quantized (INT8) inference accuracy within 1% of FP32 reference

---

## Key References & Prior Art

| Resource | Relevance |
|:---|:---|
| [CGO '25 Paper: xDSL RVV Code Generation](https://arxiv.org/html/2603.17800v1) | **Primary reference** — exact pipeline we're extending |
| [xDSL GitHub](https://github.com/xdslproject/xdsl) | Framework we build on |
| [Gemmini GitHub](https://github.com/ucb-bar/gemmini) | Hardware co-design target |
| [torch-mlir GitHub](https://github.com/llvm/torch-mlir) | PyTorch frontend |
| [RVV Code Gen Artifact](https://github.com/JieGH/RVV_code_gen_via_MLIR_xDSL) | Reference implementation from the CGO '25 paper |
| [Chipyard Docs](https://docs.chipyard.chip-ac.org/) | SoC framework for future FPGA/ASIC phases |
| [SiMa.ai Modalix](https://sima.ai/mlsoc-family/) | Performance benchmark target |
| [Apache TVM](https://tvm.apache.org/) | Competitive reference — general-purpose ML compiler |
| [NVIDIA TensorRT](https://developer.nvidia.com/tensorrt) | Competitive reference — GPU-specific inference optimizer |
