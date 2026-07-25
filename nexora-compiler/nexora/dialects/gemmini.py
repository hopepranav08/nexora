"""
Nexora Gemmini Dialect — Systolic Array Accelerator Operations.

Custom xDSL dialect that models the UC Berkeley Gemmini systolic array
accelerator as first-class MLIR IR operations. Gemmini is accessed via
the RISC-V Rocket Custom Coprocessor (RoCC) interface and provides
hardware-accelerated matrix multiplication for deep learning.

This dialect is built from Phase 2 so that the Nexora Compiler architecture
supports hardware co-design from day one. Even though FPGA/ASIC deployment
comes in later phases (9-10), modeling Gemmini operations in the IR allows:

  1. The micro-kernel generator to emit Gemmini-targeted code alongside
     RVV-targeted code from the same input model.
  2. The tiling optimizer to reason about systolic array geometry when
     selecting tile dimensions.
  3. Future hardware-software co-design where compiler performance data
     informs optimal array dimensions for the Nexora NPU.

Architecture reference (16×16 PE mesh, per project decision):
  - Systolic array: 16 × 16 Processing Elements (PEs)
  - Scratchpad SRAM: holds input matrices (activations and weights)
  - Accumulator: holds output partial sums with higher precision
  - DMA engine: transfers data between DRAM and on-chip memories
  - Dataflow modes: Weight-Stationary (WS) or Output-Stationary (OS)
  - Precision: INT8 primary, with BF16/FP32 accumulation

Memory model:
  - Two address spaces: Scratchpad (SPad) and Accumulator (Acc)
  - SPad rows: each row holds one tile-row of data (DIM elements wide)
  - Acc rows: each row holds one tile-row of accumulated partial sums
  - DMA handles DRAM ↔ SPad/Acc transfers with configurable stride

References:
    Gemmini GitHub: https://github.com/ucb-bar/gemmini
    Chipyard Docs:  https://chipyard.readthedocs.io/en/latest/Generators/Gemmini.html
    Gemmini paper:  https://arxiv.org/abs/1911.09925
"""

from __future__ import annotations

from dataclasses import dataclass

from xdsl.dialects.builtin import IndexType, IntegerAttr, StringAttr, i64
from xdsl.ir import Dialect, ParametrizedAttribute, SSAValue, TypeAttribute
from xdsl.irdl import (
    IRDLOperation,
    irdl_attr_definition,
    irdl_op_definition,
    operand_def,
    prop_def,
    traits_def,
)
from xdsl.utils.exceptions import VerifyException

# =============================================================================
# Gemmini Address Types
# =============================================================================
#
# Gemmini uses two separate on-chip memory spaces, each addressed by row.
# We model these as distinct types so the IR can statically distinguish
# between scratchpad and accumulator addresses, preventing misuse.


@irdl_attr_definition
class ScratchpadAddrType(ParametrizedAttribute, TypeAttribute):
    """
    Address type for the Gemmini scratchpad SRAM.

    The scratchpad stores input data (activations and weights) as rows
    of DIM elements each. Addresses are row indices into the scratchpad.

    In the hardware, bit 31 = 0 indicates a scratchpad address.
    The actual encoding is handled during lowering; at the IR level,
    this type simply distinguishes scratchpad from accumulator addresses.
    """

    name = "gemmini.spad_addr"


@irdl_attr_definition
class AccumulatorAddrType(ParametrizedAttribute, TypeAttribute):
    """
    Address type for the Gemmini accumulator.

    The accumulator stores partial sum results from systolic array
    computation. Each row holds DIM elements at a wider precision
    (typically INT32 or FP32) to prevent overflow during accumulation.

    In the hardware, bit 31 = 1 indicates an accumulator address.
    """

    name = "gemmini.acc_addr"


@irdl_attr_definition
class DramAddrType(ParametrizedAttribute, TypeAttribute):
    """Opaque target address in DRAM, used by Gemmini DMA operations."""

    name = "gemmini.dram_addr"


# =============================================================================
# Gemmini Configuration Operations
# =============================================================================
#
# These operations configure the Gemmini accelerator's behavior. They must
# be issued before compute operations and affect all subsequent operations
# until the next configuration change.


@irdl_op_definition
class ConfigExOp(IRDLOperation):
    """
    Configure the Gemmini execution mode.

    Maps to: `gemmini_config_ex(dataflow, activation, sys_shift, acc_shift)`

    Sets the systolic array's dataflow mode and activation function:

    Dataflow modes:
      - "WS" (Weight-Stationary): Weights are pre-loaded and held stationary
        in the PEs. Activations flow through the array. Ideal for CNNs where
        the same convolution kernel is applied to many spatial positions.
      - "OS" (Output-Stationary): Partial sums remain stationary in the PEs.
        Weights and activations flow through. Ideal for fully-connected layers
        and GEMM operations with large accumulation dimensions.

    Activation functions:
      - "none": No activation (raw GEMM output)
      - "relu": Clamp negative values to zero
      - "relu6": Clamp to [0, 6] range

    Shift parameters control the precision of output values:
      - sys_shift: right-shift applied in the systolic array
      - acc_shift: right-shift applied when reading from accumulator

    Example IR:
        gemmini.config_ex {dataflow = "WS", activation = "relu",
                           sys_shift = 0, acc_shift = 0}
    """

    name = "gemmini.config_ex"

    dataflow = prop_def(StringAttr)
    activation = prop_def(StringAttr)
    sys_shift = prop_def(IntegerAttr)
    acc_shift = prop_def(IntegerAttr)

    traits = traits_def()

    def __init__(
        self,
        dataflow: str | StringAttr = "WS",
        activation: str | StringAttr = "none",
        sys_shift: int | IntegerAttr = 0,
        acc_shift: int | IntegerAttr = 0,
    ):
        if isinstance(dataflow, str):
            dataflow = StringAttr(dataflow)
        if isinstance(activation, str):
            activation = StringAttr(activation)
        if isinstance(sys_shift, int):
            sys_shift = IntegerAttr(sys_shift, i64)
        if isinstance(acc_shift, int):
            acc_shift = IntegerAttr(acc_shift, i64)

        super().__init__(
            operands=[],
            result_types=[],
            properties={
                "dataflow": dataflow,
                "activation": activation,
                "sys_shift": sys_shift,
                "acc_shift": acc_shift,
            },
        )

    def verify_(self) -> None:
        valid_dataflow = {"WS", "OS"}
        valid_activation = {"none", "relu", "relu6"}

        if self.dataflow.data not in valid_dataflow:
            raise VerifyException(
                f"Invalid dataflow '{self.dataflow.data}', "
                f"expected one of {valid_dataflow}"
            )
        if self.activation.data not in valid_activation:
            raise VerifyException(
                f"Invalid activation '{self.activation.data}', "
                f"expected one of {valid_activation}"
            )
        if self.sys_shift.value.data < 0 or self.acc_shift.value.data < 0:
            raise VerifyException("Gemmini shift parameters must be non-negative")


@irdl_op_definition
class ConfigLdOp(IRDLOperation):
    """
    Configure the DMA load stride for subsequent mvin operations.

    Maps to: `gemmini_config_ld(stride)`

    Sets the byte stride used by the DMA engine when loading data from
    DRAM into the scratchpad. The stride determines how many bytes to
    advance in DRAM between consecutive rows loaded into the scratchpad.

    For a matrix stored in row-major order with N columns of INT8:
        stride = N (bytes, since INT8 is 1 byte per element)

    Example IR:
        gemmini.config_ld %stride
    """

    name = "gemmini.config_ld"

    stride = operand_def(IndexType)

    traits = traits_def()

    def __init__(self, stride: SSAValue):
        super().__init__(
            operands=[stride],
            result_types=[],
        )


@irdl_op_definition
class ConfigStOp(IRDLOperation):
    """
    Configure the DMA store stride for subsequent mvout operations.

    Maps to: `gemmini_config_st(stride)`

    Sets the byte stride used by the DMA engine when storing data from
    the accumulator back to DRAM.

    Example IR:
        gemmini.config_st %stride
    """

    name = "gemmini.config_st"

    stride = operand_def(IndexType)

    traits = traits_def()

    def __init__(self, stride: SSAValue):
        super().__init__(
            operands=[stride],
            result_types=[],
        )


# =============================================================================
# Gemmini Data Movement Operations (DMA)
# =============================================================================
#
# These operations transfer data between DRAM and the Gemmini's on-chip
# memories (scratchpad and accumulator). They are asynchronous — the DMA
# engine performs the transfer while the CPU continues execution. Use
# FenceOp to synchronize before accessing the transferred data.


@irdl_op_definition
class MvinOp(IRDLOperation):
    """
    Move data from DRAM into the scratchpad.

    Maps to: `gemmini_mvin(dram_addr, sp_addr)`

    Initiates a DMA transfer of one or more rows from DRAM into the
    scratchpad. The number of rows and columns transferred is determined
    by the `rows` and `cols` properties, and the DRAM stride is set by
    the most recent ConfigLdOp.

    The rows/cols properties encode the tile dimensions being loaded.
    For our 16×16 array, a typical load transfers a 16×16 tile.

    Example IR:
        gemmini.mvin %dram_ptr, %spad_addr {rows = 16, cols = 16}
    """

    name = "gemmini.mvin"

    dram_addr = operand_def(DramAddrType)
    spad_addr = operand_def(ScratchpadAddrType)

    rows = prop_def(IntegerAttr)
    cols = prop_def(IntegerAttr)

    traits = traits_def()

    def __init__(
        self,
        dram_addr: SSAValue,
        spad_addr: SSAValue,
        rows: int | IntegerAttr = 16,
        cols: int | IntegerAttr = 16,
    ):
        if isinstance(rows, int):
            rows = IntegerAttr(rows, i64)
        if isinstance(cols, int):
            cols = IntegerAttr(cols, i64)

        super().__init__(
            operands=[dram_addr, spad_addr],
            result_types=[],
            properties={"rows": rows, "cols": cols},
        )

    def verify_(self) -> None:
        if self.rows.value.data <= 0:
            raise VerifyException(
                f"rows must be positive, got {self.rows.value.data}"
            )
        if self.cols.value.data <= 0:
            raise VerifyException(
                f"cols must be positive, got {self.cols.value.data}"
            )


@irdl_op_definition
class MvoutOp(IRDLOperation):
    """
    Move data from the accumulator to DRAM.

    Maps to: `gemmini_mvout(dram_addr, acc_addr)`

    Initiates a DMA transfer of accumulated results from the accumulator
    back to DRAM. The activation function configured by ConfigExOp is
    applied during the transfer (fused activation).

    Example IR:
        gemmini.mvout %dram_ptr, %acc_addr {rows = 16, cols = 16}
    """

    name = "gemmini.mvout"

    dram_addr = operand_def(DramAddrType)
    acc_addr = operand_def(AccumulatorAddrType)

    rows = prop_def(IntegerAttr)
    cols = prop_def(IntegerAttr)

    traits = traits_def()

    def __init__(
        self,
        dram_addr: SSAValue,
        acc_addr: SSAValue,
        rows: int | IntegerAttr = 16,
        cols: int | IntegerAttr = 16,
    ):
        if isinstance(rows, int):
            rows = IntegerAttr(rows, i64)
        if isinstance(cols, int):
            cols = IntegerAttr(cols, i64)

        super().__init__(
            operands=[dram_addr, acc_addr],
            result_types=[],
            properties={"rows": rows, "cols": cols},
        )

    def verify_(self) -> None:
        if self.rows.value.data <= 0:
            raise VerifyException(
                f"rows must be positive, got {self.rows.value.data}"
            )
        if self.cols.value.data <= 0:
            raise VerifyException(
                f"cols must be positive, got {self.cols.value.data}"
            )


# =============================================================================
# Gemmini Compute Operations
# =============================================================================
#
# These operations drive the systolic array computation. The typical
# sequence for a matrix multiplication C = A × B is:
#
#   1. config_ex (set dataflow mode)
#   2. config_ld + mvin (load A and B tiles into scratchpad)
#   3. preload (prepare B tile and set accumulator destination)
#   4. compute_preloaded (feed A tile through the array)
#   5. config_st + mvout (store result from accumulator to DRAM)
#
# For accumulated operations (summing multiple partial products):
#   3'. preload (first iteration)
#   4'. compute_preloaded (first iteration)
#   5'. compute_accumulated (subsequent iterations — adds to existing acc)


@irdl_op_definition
class PreloadOp(IRDLOperation):
    """
    Preload operands for systolic array computation.

    Maps to: `gemmini_preload(bd_addr, c_addr)`

    Prepares the systolic array for computation by specifying:
      - bd_addr: scratchpad address of the B matrix tile (or D bias tile)
      - c_addr: accumulator address where the output C tile will be written

    In Weight-Stationary mode, the B matrix (weights) is loaded into the
    PEs and held stationary for multiple compute operations.

    In Output-Stationary mode, the C tile address determines where partial
    sums accumulate across multiple compute iterations.

    Example IR:
        gemmini.preload %b_spad_addr, %c_acc_addr
    """

    name = "gemmini.preload"

    bd_addr = operand_def(ScratchpadAddrType)
    c_addr = operand_def(AccumulatorAddrType)

    traits = traits_def()

    def __init__(self, bd_addr: SSAValue, c_addr: SSAValue):
        super().__init__(
            operands=[bd_addr, c_addr],
            result_types=[],
        )


@irdl_op_definition
class ComputePreloadedOp(IRDLOperation):
    """
    Execute matrix multiply with preloaded weights (first iteration).

    Maps to: `gemmini_compute_preloaded(a_addr, bd_addr)`

    Feeds the A matrix tile through the systolic array while the B matrix
    (preloaded via PreloadOp) remains stationary in the PEs. The result
    is written to the accumulator address specified in the preceding
    PreloadOp.

    This is used for the **first** partial product in a tiled GEMM.
    Subsequent partial products use ComputeAccumulatedOp to add to
    the existing accumulator values.

    The bd_addr operand here is typically set to a garbage/padding address
    for the next iteration's B tile, or to the actual next B tile address
    if pipelining preload with compute.

    Example IR:
        gemmini.compute_preloaded %a_spad_addr, %next_b_addr
    """

    name = "gemmini.compute_preloaded"

    a_addr = operand_def(ScratchpadAddrType)
    bd_addr = operand_def(ScratchpadAddrType)

    traits = traits_def()

    def __init__(self, a_addr: SSAValue, bd_addr: SSAValue):
        super().__init__(
            operands=[a_addr, bd_addr],
            result_types=[],
        )


@irdl_op_definition
class ComputeAccumulatedOp(IRDLOperation):
    """
    Execute matrix multiply with accumulation (subsequent iterations).

    Maps to: `gemmini_compute_accumulated(a_addr, bd_addr)`

    Like ComputePreloadedOp, but **adds** the result to the existing
    values in the accumulator instead of overwriting them. Used for
    subsequent partial products when tiling the k-dimension:

        C += A_tile_k * B_tile_k   (for each k-tile)

    This enables efficient tiled GEMM where matrices are too large
    to fit in the scratchpad in a single tile.

    Example IR:
        gemmini.compute_accumulated %a_spad_addr, %next_b_addr
    """

    name = "gemmini.compute_accumulated"

    a_addr = operand_def(ScratchpadAddrType)
    bd_addr = operand_def(ScratchpadAddrType)

    traits = traits_def()

    def __init__(self, a_addr: SSAValue, bd_addr: SSAValue):
        super().__init__(
            operands=[a_addr, bd_addr],
            result_types=[],
        )


# =============================================================================
# Gemmini Synchronization Operations
# =============================================================================


@irdl_op_definition
class FenceOp(IRDLOperation):
    """
    Memory fence: wait for all pending Gemmini operations to complete.

    Maps to: `gemmini_fence()`

    Stalls the CPU until all outstanding DMA transfers and systolic array
    computations have finished. Must be issued before the CPU accesses
    data that was written by Gemmini (e.g., reading mvout results from
    DRAM), or before Gemmini reads data that the CPU just wrote.

    Example IR:
        gemmini.fence
    """

    name = "gemmini.fence"

    traits = traits_def()

    def __init__(self):
        super().__init__(
            operands=[],
            result_types=[],
        )


@irdl_op_definition
class FlushOp(IRDLOperation):
    """
    Flush the Gemmini TLB and pipeline.

    Maps to: `gemmini_flush(skip)`

    Flushes internal state. The `skip` parameter indicates how many
    subsequent instructions to skip (used for pipeline management).
    Typically called with skip=0 at the beginning of a Gemmini
    computation session.

    Example IR:
        gemmini.flush {skip = 0}
    """

    name = "gemmini.flush"

    skip = prop_def(IntegerAttr)

    traits = traits_def()

    def __init__(self, skip: int | IntegerAttr = 0):
        if isinstance(skip, int):
            skip = IntegerAttr(skip, i64)

        super().__init__(
            operands=[],
            result_types=[],
            properties={"skip": skip},
        )

    def verify_(self) -> None:
        if self.skip.value.data < 0:
            raise VerifyException("Gemmini flush skip must be non-negative")


# =============================================================================
# Gemmini Hardware Configuration (Compile-Time Constants)
# =============================================================================
#
# These are not MLIR operations — they are Python dataclasses that hold
# the hardware parameters of a specific Gemmini configuration. The tiling
# optimizer and micro-kernel generator use these to select optimal tile
# sizes and memory allocation strategies.


@dataclass(frozen=True)
class GemminiHWConfig:
    """
    Hardware parameters for a specific Gemmini accelerator instance.

    These parameters are set at Chisel generation time (RTL synthesis)
    and cannot be changed at runtime. The compiler must know them to
    generate correctly-tiled code.

    The default configuration matches our project decision: 16×16 PE mesh,
    which provides a good balance between compute density and area
    efficiency for edge AI workloads.

    Attributes:
        mesh_rows: Number of PE rows in the systolic array.
        mesh_cols: Number of PE columns in the systolic array.
        tile_rows: Number of rows per tile (usually 1 for basic configs).
        tile_cols: Number of columns per tile (usually 1 for basic configs).
        dim: Effective array dimension = mesh_rows × tile_rows.
             This is the size of one matrix tile processed per compute.
        spad_rows: Total rows available in scratchpad SRAM.
        acc_rows: Total rows available in the accumulator.
        input_type: Precision of input data ("int8", "bf16", "fp32").
        acc_type: Precision of accumulator ("int32", "fp32").
        dataflow: Default dataflow mode ("WS" or "OS").
    """

    mesh_rows: int = 16
    mesh_cols: int = 16
    tile_rows: int = 1
    tile_cols: int = 1
    spad_rows: int = 4096
    acc_rows: int = 1024
    input_type: str = "int8"
    acc_type: str = "int32"
    dataflow: str = "WS"

    def __post_init__(self) -> None:
        dimensions = (self.mesh_rows, self.mesh_cols, self.tile_rows, self.tile_cols)
        if any(dimension <= 0 for dimension in dimensions):
            raise ValueError("Gemmini mesh and tile dimensions must be positive")
        if self.spad_rows <= 0 or self.acc_rows <= 0:
            raise ValueError("Gemmini scratchpad and accumulator rows must be positive")
        if self.mesh_rows * self.tile_rows != self.mesh_cols * self.tile_cols:
            raise ValueError(
                "Nexora currently supports square Gemmini array dimensions"
            )
        if self.input_type not in {"int8", "bf16", "fp32"}:
            raise ValueError("Unsupported Gemmini input_type")
        if self.acc_type not in {"int32", "fp32"}:
            raise ValueError("Unsupported Gemmini acc_type")
        if self.dataflow not in {"WS", "OS"}:
            raise ValueError("Gemmini dataflow must be 'WS' or 'OS'")

    @property
    def dim(self) -> int:
        """Effective (square) array dimension processed by one compute call."""
        return self.mesh_rows * self.tile_rows

    @property
    def spad_size_bytes(self) -> int:
        """Total scratchpad capacity in bytes."""
        elem_bytes = {"int8": 1, "bf16": 2, "fp32": 4}[self.input_type]
        return self.spad_rows * self.dim * elem_bytes

    @property
    def acc_size_bytes(self) -> int:
        """Total accumulator capacity in bytes."""
        elem_bytes = {"int32": 4, "fp32": 4}[self.acc_type]
        return self.acc_rows * self.dim * elem_bytes

    @property
    def peak_ops_per_cycle(self) -> int:
        """Peak operations per cycle (one MAC per PE per cycle)."""
        return self.mesh_rows * self.mesh_cols * self.tile_rows * self.tile_cols

    def max_tiles_in_spad(self, tile_dim: int | None = None) -> int:
        """
        How many square tiles of size tile_dim×tile_dim fit in the scratchpad.

        Defaults to this array's own `dim` when no tile size is given.
        """
        # `tile_dim or self.dim` would be wrong: 0 is falsy, so an explicit
        # tile_dim=0 would silently fall back to self.dim and return a
        # plausible-looking count instead of rejecting the input. Only None
        # means "use the default".
        td = self.dim if tile_dim is None else tile_dim
        if td <= 0:
            raise ValueError("tile_dim must be positive")
        return self.spad_rows // td

    def __repr__(self) -> str:
        return (
            f"GemminiHWConfig("
            f"mesh={self.mesh_rows}×{self.mesh_cols}, "
            f"dim={self.dim}, "
            f"spad={self.spad_rows} rows ({self.spad_size_bytes} B), "
            f"acc={self.acc_rows} rows ({self.acc_size_bytes} B), "
            f"input={self.input_type}, acc={self.acc_type}, "
            f"dataflow={self.dataflow})"
        )


# Default hardware configuration matching project decision
DEFAULT_GEMMINI_CONFIG = GemminiHWConfig(
    mesh_rows=16,
    mesh_cols=16,
    tile_rows=1,
    tile_cols=1,
    spad_rows=4096,
    acc_rows=1024,
    input_type="int8",
    acc_type="int32",
    dataflow="WS",
)


# =============================================================================
# Dialect Registration
# =============================================================================

Gemmini = Dialect(
    "gemmini",
    [
        # Configuration
        ConfigExOp,
        ConfigLdOp,
        ConfigStOp,
        # Data movement (DMA)
        MvinOp,
        MvoutOp,
        # Compute
        PreloadOp,
        ComputePreloadedOp,
        ComputeAccumulatedOp,
        # Synchronization
        FenceOp,
        FlushOp,
    ],
    [
        ScratchpadAddrType,
        AccumulatorAddrType,
        DramAddrType,
    ],
)
