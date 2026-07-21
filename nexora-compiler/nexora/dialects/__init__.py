"""
Nexora custom MLIR dialects.

This package contains custom xDSL dialect definitions that model
hardware-specific operations as first-class MLIR IR operations:

  - RVV Dialect: RISC-V Vector extension intrinsics for CPU-based
    inference (FP32, FP16, INT8 precisions with full quantization
    pipeline support).

  - Gemmini Dialect: UC Berkeley Gemmini systolic array accelerator
    operations for hardware co-design (scratchpad management, DMA
    transfers, compute scheduling, and synchronization).
"""
