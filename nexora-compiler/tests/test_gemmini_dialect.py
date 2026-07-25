"""
Tests for the Nexora Gemmini dialect.

These tests verify that every operation in our custom Gemmini dialect:
  1. Can be constructed with correct operand types and properties
  2. Produces valid xDSL IR that passes verification
  3. Rejects invalid configurations (negative tests)
  4. Chains correctly in end-to-end systolic array compute patterns

Coverage:
  - Address types (ScratchpadAddr, AccumulatorAddr)
  - Configuration operations (config_ex, config_ld, config_st)
  - DMA operations (mvin, mvout)
  - Compute operations (preload, compute_preloaded, compute_accumulated)
  - Synchronization operations (fence, flush)
  - GemminiHWConfig hardware parameter modeling
  - End-to-end GEMM computation pattern
"""

from __future__ import annotations

import pytest
from xdsl.context import Context
from xdsl.dialects.builtin import IndexType
from xdsl.ir import Block
from xdsl.utils.exceptions import VerifyException

from nexora.dialects.gemmini import (
    DEFAULT_GEMMINI_CONFIG,
    AccumulatorAddrType,
    ComputeAccumulatedOp,
    ComputePreloadedOp,
    # Configuration
    ConfigExOp,
    ConfigLdOp,
    ConfigStOp,
    DramAddrType,
    # Synchronization
    FenceOp,
    FlushOp,
    Gemmini,
    # Hardware config
    GemminiHWConfig,
    # Data movement
    MvinOp,
    MvoutOp,
    # Compute
    PreloadOp,
    # Types
    ScratchpadAddrType,
)


def get_context() -> Context:
    """Create an xDSL context with our Gemmini dialect registered."""
    ctx = Context()
    ctx.register_dialect("gemmini", lambda: Gemmini)
    return ctx


# =============================================================================
# Address Type Tests
# =============================================================================


class TestGemminiTypes:
    """Tests for Gemmini address type definitions."""

    def test_scratchpad_addr_type(self) -> None:
        """ScratchpadAddrType can be instantiated and has correct name."""
        ty = ScratchpadAddrType()
        assert ty.name == "gemmini.spad_addr"

    def test_accumulator_addr_type(self) -> None:
        """AccumulatorAddrType can be instantiated and has correct name."""
        ty = AccumulatorAddrType()
        assert ty.name == "gemmini.acc_addr"

    def test_types_are_distinct(self) -> None:
        """Scratchpad and accumulator types must not be the same class."""
        spad = ScratchpadAddrType()
        acc = AccumulatorAddrType()
        assert type(spad) is not type(acc)

    def test_dram_addr_type(self) -> None:
        """DRAM addresses are distinct from Gemmini-local address spaces."""
        dram = DramAddrType()
        assert dram.name == "gemmini.dram_addr"
        assert type(dram) is not type(ScratchpadAddrType())
        assert type(dram) is not type(AccumulatorAddrType())


# =============================================================================
# Configuration Operation Tests
# =============================================================================


class TestConfigExOp:
    """Tests for the execution configuration operation."""

    def test_default_construction(self) -> None:
        """ConfigExOp can be created with default values."""
        op = ConfigExOp()

        assert op.dataflow.data == "WS"
        assert op.activation.data == "none"
        assert op.sys_shift.value.data == 0
        assert op.acc_shift.value.data == 0

    def test_weight_stationary_mode(self) -> None:
        """ConfigExOp can be set to Weight-Stationary mode."""
        op = ConfigExOp(dataflow="WS", activation="none")
        op.verify()
        assert op.dataflow.data == "WS"

    def test_output_stationary_mode(self) -> None:
        """ConfigExOp can be set to Output-Stationary mode."""
        op = ConfigExOp(dataflow="OS", activation="none")
        op.verify()
        assert op.dataflow.data == "OS"

    def test_relu_activation(self) -> None:
        """ConfigExOp can configure ReLU activation."""
        op = ConfigExOp(activation="relu")
        op.verify()
        assert op.activation.data == "relu"

    def test_relu6_activation(self) -> None:
        """ConfigExOp can configure ReLU6 activation."""
        op = ConfigExOp(activation="relu6")
        op.verify()
        assert op.activation.data == "relu6"

    def test_with_shift_parameters(self) -> None:
        """ConfigExOp accepts custom shift parameters."""
        op = ConfigExOp(dataflow="WS", activation="relu", sys_shift=3, acc_shift=2)
        op.verify()
        assert op.sys_shift.value.data == 3
        assert op.acc_shift.value.data == 2

    def test_invalid_dataflow_rejected(self) -> None:
        """ConfigExOp rejects invalid dataflow modes."""
        op = ConfigExOp(dataflow="INVALID")
        with pytest.raises(VerifyException, match="Invalid dataflow"):
            op.verify()

    def test_invalid_activation_rejected(self) -> None:
        """ConfigExOp rejects invalid activation functions."""
        op = ConfigExOp(activation="sigmoid")
        with pytest.raises(VerifyException, match="Invalid activation"):
            op.verify()

    def test_negative_shifts_rejected(self) -> None:
        """Hardware shift fields are unsigned and cannot be negative."""
        op = ConfigExOp(sys_shift=-1)
        with pytest.raises(VerifyException, match="non-negative"):
            op.verify()


class TestConfigLdOp:
    """Tests for the DMA load stride configuration."""

    def test_basic_construction(self) -> None:
        """ConfigLdOp can be created with a stride operand."""
        block = Block(arg_types=[IndexType()])
        stride = block.args[0]

        op = ConfigLdOp(stride)
        block.add_op(op)

        assert len(op.results) == 0


class TestConfigStOp:
    """Tests for the DMA store stride configuration."""

    def test_basic_construction(self) -> None:
        """ConfigStOp can be created with a stride operand."""
        block = Block(arg_types=[IndexType()])
        stride = block.args[0]

        op = ConfigStOp(stride)
        block.add_op(op)

        assert len(op.results) == 0


# =============================================================================
# DMA Operation Tests
# =============================================================================


class TestMvinOp:
    """Tests for the DRAM → scratchpad DMA operation."""

    def test_default_tile_size(self) -> None:
        """MvinOp defaults to 16×16 tile (matching our 16×16 array)."""
        block = Block(arg_types=[DramAddrType(), ScratchpadAddrType()])
        dram_addr, spad_addr = block.args

        op = MvinOp(dram_addr, spad_addr)
        block.add_op(op)

        assert op.rows.value.data == 16
        assert op.cols.value.data == 16

    def test_custom_tile_size(self) -> None:
        """MvinOp accepts custom tile dimensions."""
        block = Block(arg_types=[DramAddrType(), ScratchpadAddrType()])
        dram_addr, spad_addr = block.args

        op = MvinOp(dram_addr, spad_addr, rows=8, cols=8)
        block.add_op(op)

        assert op.rows.value.data == 8
        assert op.cols.value.data == 8

    def test_verification_passes(self) -> None:
        """MvinOp with valid dimensions passes verification."""
        block = Block(arg_types=[DramAddrType(), ScratchpadAddrType()])
        dram_addr, spad_addr = block.args

        op = MvinOp(dram_addr, spad_addr, rows=16, cols=16)
        block.add_op(op)
        op.verify()

    @pytest.mark.parametrize(
        ("rows", "cols"),
        [(0, 16), (16, 0), (-1, 16), (16, -1)],
    )
    def test_non_positive_dimensions_rejected(self, rows: int, cols: int) -> None:
        """
        A DMA transfer of zero or negative rows/cols is meaningless.

        The tile dimensions become part of the RoCC command encoding, so an
        out-of-range value would be silently truncated into a wrong-sized
        transfer rather than failing loudly on hardware.
        """
        block = Block(arg_types=[DramAddrType(), ScratchpadAddrType()])
        dram_addr, spad_addr = block.args

        op = MvinOp(dram_addr, spad_addr, rows=rows, cols=cols)
        block.add_op(op)

        with pytest.raises(VerifyException, match="must be positive"):
            op.verify()


class TestMvoutOp:
    """Tests for the accumulator → DRAM DMA operation."""

    def test_default_tile_size(self) -> None:
        """MvoutOp defaults to 16×16 tile."""
        block = Block(arg_types=[DramAddrType(), AccumulatorAddrType()])
        dram_addr, acc_addr = block.args

        op = MvoutOp(dram_addr, acc_addr)
        block.add_op(op)

        assert op.rows.value.data == 16
        assert op.cols.value.data == 16

    def test_custom_tile_size(self) -> None:
        """MvoutOp accepts custom tile dimensions."""
        block = Block(arg_types=[DramAddrType(), AccumulatorAddrType()])
        dram_addr, acc_addr = block.args

        op = MvoutOp(dram_addr, acc_addr, rows=4, cols=16)
        block.add_op(op)

        assert op.rows.value.data == 4
        assert op.cols.value.data == 16

    @pytest.mark.parametrize(
        ("rows", "cols"),
        [(0, 16), (16, 0), (-1, 16), (16, -1)],
    )
    def test_non_positive_dimensions_rejected(self, rows: int, cols: int) -> None:
        """Writing back zero or negative rows/cols is meaningless."""
        block = Block(arg_types=[DramAddrType(), AccumulatorAddrType()])
        dram_addr, acc_addr = block.args

        op = MvoutOp(dram_addr, acc_addr, rows=rows, cols=cols)
        block.add_op(op)

        with pytest.raises(VerifyException, match="must be positive"):
            op.verify()


# =============================================================================
# Compute Operation Tests
# =============================================================================


class TestPreloadOp:
    """Tests for the systolic array preload operation."""

    def test_basic_construction(self) -> None:
        """PreloadOp can be created with B and C addresses."""
        block = Block(arg_types=[ScratchpadAddrType(), AccumulatorAddrType()])
        bd_addr, c_addr = block.args

        op = PreloadOp(bd_addr, c_addr)
        block.add_op(op)

        assert len(op.results) == 0


class TestComputePreloadedOp:
    """Tests for the compute-with-preloaded-weights operation."""

    def test_basic_construction(self) -> None:
        """ComputePreloadedOp can be created."""
        block = Block(arg_types=[ScratchpadAddrType(), ScratchpadAddrType()])
        a_addr, bd_addr = block.args

        op = ComputePreloadedOp(a_addr, bd_addr)
        block.add_op(op)

        assert len(op.results) == 0


class TestComputeAccumulatedOp:
    """Tests for the compute-with-accumulation operation."""

    def test_basic_construction(self) -> None:
        """ComputeAccumulatedOp can be created."""
        block = Block(arg_types=[ScratchpadAddrType(), ScratchpadAddrType()])
        a_addr, bd_addr = block.args

        op = ComputeAccumulatedOp(a_addr, bd_addr)
        block.add_op(op)

        assert len(op.results) == 0


# =============================================================================
# Synchronization Operation Tests
# =============================================================================


class TestFenceOp:
    """Tests for the memory fence operation."""

    def test_basic_construction(self) -> None:
        """FenceOp can be created with no operands."""
        op = FenceOp()
        assert len(op.results) == 0
        assert len(op.operands) == 0


class TestFlushOp:
    """Tests for the pipeline flush operation."""

    def test_default_skip(self) -> None:
        """FlushOp defaults to skip=0."""
        op = FlushOp()
        assert op.skip.value.data == 0

    def test_custom_skip(self) -> None:
        """FlushOp accepts a custom skip count."""
        op = FlushOp(skip=5)
        assert op.skip.value.data == 5

    def test_negative_skip_rejected(self) -> None:
        op = FlushOp(skip=-1)
        with pytest.raises(VerifyException, match="non-negative"):
            op.verify()


# =============================================================================
# GemminiHWConfig Tests
# =============================================================================


class TestGemminiHWConfig:
    """Tests for the hardware configuration dataclass."""

    def test_default_config(self) -> None:
        """Default config matches the project decision (16×16 mesh)."""
        cfg = DEFAULT_GEMMINI_CONFIG
        assert cfg.mesh_rows == 16
        assert cfg.mesh_cols == 16
        assert cfg.dim == 16
        assert cfg.input_type == "int8"
        assert cfg.acc_type == "int32"
        assert cfg.dataflow == "WS"

    def test_effective_dimension(self) -> None:
        """dim = mesh_rows × tile_rows."""
        cfg = GemminiHWConfig(mesh_rows=16, tile_rows=1)
        assert cfg.dim == 16

        cfg2 = GemminiHWConfig(mesh_rows=8, tile_rows=2)
        assert cfg2.dim == 16

    def test_spad_size_int8(self) -> None:
        """Scratchpad size for INT8: spad_rows × dim × 1 byte."""
        cfg = GemminiHWConfig(
            mesh_rows=16, tile_rows=1, spad_rows=4096, input_type="int8"
        )
        # 4096 rows × 16 elements × 1 byte = 65536 bytes = 64 KB
        assert cfg.spad_size_bytes == 65536

    def test_spad_size_fp32(self) -> None:
        """Scratchpad size for FP32: spad_rows × dim × 4 bytes."""
        cfg = GemminiHWConfig(
            mesh_rows=16, tile_rows=1, spad_rows=4096, input_type="fp32"
        )
        # 4096 rows × 16 elements × 4 bytes = 262144 bytes = 256 KB
        assert cfg.spad_size_bytes == 262144

    def test_acc_size(self) -> None:
        """Accumulator size: acc_rows × dim × 4 bytes (INT32)."""
        cfg = GemminiHWConfig(
            mesh_rows=16, tile_rows=1, acc_rows=1024, acc_type="int32"
        )
        # 1024 rows × 16 elements × 4 bytes = 65536 bytes = 64 KB
        assert cfg.acc_size_bytes == 65536

    def test_peak_ops_per_cycle(self) -> None:
        """Peak ops = mesh_rows × mesh_cols × tile_rows × tile_cols."""
        cfg = GemminiHWConfig(mesh_rows=16, mesh_cols=16, tile_rows=1, tile_cols=1)
        assert cfg.peak_ops_per_cycle == 256

    def test_max_tiles_in_spad(self) -> None:
        """Calculate how many tiles fit in the scratchpad."""
        cfg = GemminiHWConfig(mesh_rows=16, tile_rows=1, spad_rows=4096)
        # Each 16×16 tile uses 16 rows, so 4096/16 = 256 tiles
        assert cfg.max_tiles_in_spad() == 256

    def test_max_tiles_in_spad_custom_tile_dim(self) -> None:
        """An explicit tile_dim overrides the array's own dimension."""
        cfg = GemminiHWConfig(mesh_rows=16, tile_rows=1, spad_rows=4096)
        assert cfg.max_tiles_in_spad(tile_dim=32) == 128

    @pytest.mark.parametrize("tile_dim", [0, -1])
    def test_max_tiles_in_spad_rejects_non_positive(self, tile_dim: int) -> None:
        """
        A non-positive tile_dim is rejected rather than dividing by zero.

        The tiling optimizer calls this while searching candidate tile sizes,
        so a bad candidate must fail loudly instead of raising an opaque
        ZeroDivisionError from inside the search.
        """
        cfg = GemminiHWConfig(mesh_rows=16, tile_rows=1, spad_rows=4096)

        with pytest.raises(ValueError, match="tile_dim must be positive"):
            cfg.max_tiles_in_spad(tile_dim=tile_dim)

    def test_custom_config(self) -> None:
        """Custom configuration can be created."""
        cfg = GemminiHWConfig(
            mesh_rows=32, mesh_cols=32, tile_rows=1, tile_cols=1,
            spad_rows=8192, acc_rows=2048,
            input_type="int8", acc_type="int32", dataflow="OS"
        )
        assert cfg.dim == 32
        assert cfg.peak_ops_per_cycle == 1024
        assert cfg.dataflow == "OS"

    @pytest.mark.parametrize(
        "kwargs",
        [
            {"mesh_rows": 0},
            {"spad_rows": 0},
            {"mesh_rows": 16, "mesh_cols": 8},
            {"input_type": "float64"},
            {"acc_type": "int16"},
            {"dataflow": "invalid"},
        ],
    )
    def test_invalid_configs_rejected(self, kwargs: dict[str, object]) -> None:
        with pytest.raises(ValueError):
            GemminiHWConfig(**kwargs)  # type: ignore[arg-type]

    def test_repr(self) -> None:
        """Config has a readable string representation."""
        cfg = DEFAULT_GEMMINI_CONFIG
        r = repr(cfg)
        assert "16×16" in r
        assert "int8" in r
        assert "WS" in r


# =============================================================================
# Dialect Registration Tests
# =============================================================================


class TestDialectRegistration:
    """Tests for the Gemmini dialect registration."""

    def test_dialect_name(self) -> None:
        """Dialect has the correct name."""
        assert Gemmini.name == "gemmini"

    def test_dialect_operations_count(self) -> None:
        """Dialect contains the expected number of operations."""
        # 3 config + 2 DMA + 3 compute + 2 sync = 10
        assert len(list(Gemmini.operations)) == 10

    def test_dialect_operations(self) -> None:
        """Dialect contains all defined operations."""
        op_names = {op.name for op in Gemmini.operations}
        expected = {
            "gemmini.config_ex",
            "gemmini.config_ld",
            "gemmini.config_st",
            "gemmini.mvin",
            "gemmini.mvout",
            "gemmini.preload",
            "gemmini.compute_preloaded",
            "gemmini.compute_accumulated",
            "gemmini.fence",
            "gemmini.flush",
        }
        assert op_names == expected

    def test_dialect_types(self) -> None:
        """Dialect contains all defined types."""
        type_names = {ty.name for ty in Gemmini.attributes}
        expected = {
            "gemmini.spad_addr",
            "gemmini.acc_addr",
            "gemmini.dram_addr",
        }
        assert type_names == expected

    def test_context_registration(self) -> None:
        """Dialect can be registered with an xDSL Context."""
        ctx = get_context()
        ctx.load_registered_dialect("gemmini")


# =============================================================================
# End-to-End Gemmini Compute Pattern Tests
# =============================================================================


class TestEndToEndGemmini:
    """
    Integration tests: build realistic Gemmini operation sequences
    that model a complete GEMM computation on the systolic array.
    """

    def test_single_tile_gemm(self) -> None:
        """
        Build the full sequence for a single-tile GEMM:
          C[16×16] = A[16×16] × B[16×16]

        Sequence:
          1. Flush (initialize)
          2. Config execution (WS mode, no activation)
          3. Config load stride
          4. Load A tile into scratchpad
          5. Load B tile into scratchpad
          6. Preload B and set output accumulator address
          7. Compute with preloaded weights
          8. Config store stride
          9. Move result from accumulator to DRAM
          10. Fence (wait for completion)
        """
        block = Block(
            arg_types=[
                DramAddrType(),  # dram_addr_a
                DramAddrType(),  # dram_addr_b
                DramAddrType(),  # dram_addr_c
                ScratchpadAddrType(),  # spad_addr_a (row 0)
                ScratchpadAddrType(),  # spad_addr_b (row 16)
                AccumulatorAddrType(),  # acc_addr_c (row 0)
                IndexType(),  # load_stride (bytes)
                IndexType(),  # store_stride (bytes)
                ScratchpadAddrType(),  # garbage_addr (padding)
            ]
        )
        (dram_a, dram_b, dram_c, sp_a, sp_b, acc_c,
         ld_stride, st_stride, garbage) = block.args

        # 1. Flush
        flush = FlushOp(skip=0)
        block.add_op(flush)

        # 2. Configure execution: Weight-Stationary, no activation
        config_ex = ConfigExOp(dataflow="WS", activation="none")
        block.add_op(config_ex)

        # 3. Configure load stride
        config_ld = ConfigLdOp(ld_stride)
        block.add_op(config_ld)

        # 4. Load A tile: DRAM → scratchpad row 0
        mvin_a = MvinOp(dram_a, sp_a, rows=16, cols=16)
        block.add_op(mvin_a)

        # 5. Load B tile: DRAM → scratchpad row 16
        mvin_b = MvinOp(dram_b, sp_b, rows=16, cols=16)
        block.add_op(mvin_b)

        # 6. Preload B matrix and set output address
        preload = PreloadOp(sp_b, acc_c)
        block.add_op(preload)

        # 7. Compute: feed A through the array
        compute = ComputePreloadedOp(sp_a, garbage)
        block.add_op(compute)

        # 8. Configure store stride
        config_st = ConfigStOp(st_stride)
        block.add_op(config_st)

        # 9. Move result from accumulator to DRAM
        mvout = MvoutOp(dram_c, acc_c, rows=16, cols=16)
        block.add_op(mvout)

        # 10. Fence
        fence = FenceOp()
        block.add_op(fence)

        # Verify all operations
        for op in block.ops:
            op.verify()

    def test_tiled_gemm_with_accumulation(self) -> None:
        """
        Build the sequence for a tiled GEMM with k-dimension accumulation:
          C[16×16] = A[16×k] × B[k×16], tiled along k in chunks of 16

        First k-tile uses compute_preloaded (overwrites accumulator).
        Subsequent k-tiles use compute_accumulated (adds to accumulator).
        """
        block = Block(
            arg_types=[
                ScratchpadAddrType(),  # sp_a_tile0
                ScratchpadAddrType(),  # sp_a_tile1
                ScratchpadAddrType(),  # sp_b_tile0
                ScratchpadAddrType(),  # sp_b_tile1
                AccumulatorAddrType(),  # acc_c
                ScratchpadAddrType(),  # garbage
            ]
        )
        sp_a0, sp_a1, sp_b0, sp_b1, acc_c, garbage = block.args

        # First k-tile: preload + compute_preloaded
        preload0 = PreloadOp(sp_b0, acc_c)
        block.add_op(preload0)

        compute0 = ComputePreloadedOp(sp_a0, garbage)
        block.add_op(compute0)

        # Second k-tile: preload + compute_accumulated (adds to existing acc)
        preload1 = PreloadOp(sp_b1, acc_c)
        block.add_op(preload1)

        compute1 = ComputeAccumulatedOp(sp_a1, garbage)
        block.add_op(compute1)

        # Verify all
        for op in block.ops:
            op.verify()

    def test_gemm_with_fused_relu(self) -> None:
        """
        Test fused activation: the activation function configured in
        config_ex is applied during mvout (hardware-fused activation).
        """
        block = Block(
            arg_types=[DramAddrType(), AccumulatorAddrType(), IndexType()]
        )
        dram_c, acc_c, st_stride = block.args

        # Configure with ReLU activation
        config_ex = ConfigExOp(dataflow="WS", activation="relu")
        block.add_op(config_ex)

        config_st = ConfigStOp(st_stride)
        block.add_op(config_st)

        # MvOut applies ReLU during the transfer (fused)
        mvout = MvoutOp(dram_c, acc_c, rows=16, cols=16)
        block.add_op(mvout)

        for op in block.ops:
            op.verify()
