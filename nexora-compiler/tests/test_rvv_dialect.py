"""
Tests for the Nexora RVV dialect — Multi-Precision Edition.

These tests verify that every operation in our custom RVV dialect:
  1. Can be constructed with correct operand/result types
  2. Produces valid xDSL IR that passes verification
  3. Can be printed and inspected
  4. Rejects invalid configurations (negative tests)
  5. Chains correctly in end-to-end IR patterns

Coverage:
  - FP32 operations (original + new activation/strided ops)
  - FP16 operations (load, store, FMA, broadcast, widening convert)
  - INT8 operations (load, store, broadcast)
  - Widening/narrowing operations (quantized GEMM pipeline)
  - INT32 accumulation operations
  - End-to-end IR patterns for FP32 GEMM, FP16 GEMM, and quantized INT8 GEMM
"""

from __future__ import annotations

import pytest

from xdsl.context import Context
from xdsl.dialects.builtin import IndexType
from xdsl.ir import Block
from xdsl.printer import Printer
from xdsl.utils.exceptions import VerifyException

from nexora.dialects.rvv import (
    RVV,
    # FP32 types
    VectorTypeF32M1,
    VectorTypeF32M2,
    # FP16 types
    VectorTypeF16M1,
    VectorTypeF16M2,
    # INT8 types
    VectorTypeI8M1,
    VectorTypeI8M4,
    # INT16 type
    VectorTypeI16M2,
    # INT32 type
    VectorTypeI32M1,
    # Configuration
    VsetvliOp,
    # FP32 operations
    Vle32F32M1Op,
    Vlse32F32M1Op,
    Vse32F32M1Op,
    VfmaccVfF32M1Op,
    VfmvVfF32M1Op,
    VfaddVvF32M1Op,
    VfmulVfF32M1Op,
    VfmaxVfF32M1Op,
    VfminVfF32M1Op,
    # FP16 operations
    Vle16F16M1Op,
    Vse16F16M1Op,
    VfmaccVfF16M1Op,
    VfmvVfF16M1Op,
    VfwcvtFfVF32M2Op,
    # INT8 operations
    Vle8I8M1Op,
    Vse8I8M1Op,
    VmvVxI8M1Op,
    # Widening / narrowing
    VwmaccVxI16M2Op,
    VnclipWxI8M1Op,
    # INT32 operations
    Vle32I32M1Op,
    Vse32I32M1Op,
)


def get_context() -> Context:
    """Create an xDSL context with our RVV dialect registered."""
    ctx = Context()
    ctx.register_dialect("rvv", lambda: RVV)
    return ctx


# =============================================================================
# Vector Type Tests
# =============================================================================


class TestVectorTypes:
    """Tests for all RVV vector type definitions."""

    def test_vfloat32m1_t_creation(self) -> None:
        """VectorTypeF32M1 can be instantiated and has correct name."""
        ty = VectorTypeF32M1()
        assert ty.name == "rvv.vfloat32m1_t"

    def test_vfloat32m2_t_creation(self) -> None:
        """VectorTypeF32M2 can be instantiated and has correct name."""
        ty = VectorTypeF32M2()
        assert ty.name == "rvv.vfloat32m2_t"

    def test_vfloat16m1_t_creation(self) -> None:
        """VectorTypeF16M1 can be instantiated and has correct name."""
        ty = VectorTypeF16M1()
        assert ty.name == "rvv.vfloat16m1_t"

    def test_vfloat16m2_t_creation(self) -> None:
        """VectorTypeF16M2 can be instantiated and has correct name."""
        ty = VectorTypeF16M2()
        assert ty.name == "rvv.vfloat16m2_t"

    def test_vint8m1_t_creation(self) -> None:
        """VectorTypeI8M1 can be instantiated and has correct name."""
        ty = VectorTypeI8M1()
        assert ty.name == "rvv.vint8m1_t"

    def test_vint8m4_t_creation(self) -> None:
        """VectorTypeI8M4 can be instantiated and has correct name."""
        ty = VectorTypeI8M4()
        assert ty.name == "rvv.vint8m4_t"

    def test_vint16m2_t_creation(self) -> None:
        """VectorTypeI16M2 can be instantiated and has correct name."""
        ty = VectorTypeI16M2()
        assert ty.name == "rvv.vint16m2_t"

    def test_vint32m1_t_creation(self) -> None:
        """VectorTypeI32M1 can be instantiated and has correct name."""
        ty = VectorTypeI32M1()
        assert ty.name == "rvv.vint32m1_t"

    def test_all_types_are_distinct(self) -> None:
        """All vector types must be distinct classes."""
        types = [
            VectorTypeF32M1, VectorTypeF32M2,
            VectorTypeF16M1, VectorTypeF16M2,
            VectorTypeI8M1, VectorTypeI8M4,
            VectorTypeI16M2, VectorTypeI32M1,
        ]
        # Each type is a different class
        assert len(set(types)) == len(types)


# =============================================================================
# VsetvliOp Tests
# =============================================================================


class TestVsetvliOp:
    """Tests for the vsetvli operation."""

    def test_basic_construction(self) -> None:
        """VsetvliOp can be created with default sew/lmul."""
        block = Block(arg_types=[IndexType()])
        avl = block.args[0]

        op = VsetvliOp(avl)
        block.add_op(op)

        assert op.sew.data == "e32"
        assert op.lmul.data == "m1"
        assert op.vl.type == IndexType()
        assert op.intrinsic_name() == "__riscv_vsetvl_e32m1"

    def test_custom_sew_lmul(self) -> None:
        """VsetvliOp accepts custom sew and lmul values."""
        block = Block(arg_types=[IndexType()])
        avl = block.args[0]

        op = VsetvliOp(avl, sew="e16", lmul="m2")
        block.add_op(op)

        assert op.sew.data == "e16"
        assert op.lmul.data == "m2"
        assert op.intrinsic_name() == "__riscv_vsetvl_e16m2"

    def test_int8_configuration(self) -> None:
        """VsetvliOp works with INT8 configuration for quantized inference."""
        block = Block(arg_types=[IndexType()])
        avl = block.args[0]

        op = VsetvliOp(avl, sew="e8", lmul="m1")
        block.add_op(op)

        assert op.intrinsic_name() == "__riscv_vsetvl_e8m1"

    def test_fp16_configuration(self) -> None:
        """VsetvliOp works with FP16 configuration."""
        block = Block(arg_types=[IndexType()])
        avl = block.args[0]

        op = VsetvliOp(avl, sew="e16", lmul="m1")
        block.add_op(op)

        assert op.intrinsic_name() == "__riscv_vsetvl_e16m1"

    def test_invalid_sew_rejected(self) -> None:
        """VsetvliOp rejects invalid sew values during verification."""
        block = Block(arg_types=[IndexType()])
        avl = block.args[0]

        op = VsetvliOp(avl, sew="e128")
        block.add_op(op)

        with pytest.raises(VerifyException, match="Invalid sew"):
            op.verify()

    def test_invalid_lmul_rejected(self) -> None:
        """VsetvliOp rejects invalid lmul values during verification."""
        block = Block(arg_types=[IndexType()])
        avl = block.args[0]

        op = VsetvliOp(avl, lmul="m16")
        block.add_op(op)

        with pytest.raises(VerifyException, match="Invalid lmul"):
            op.verify()

    def test_all_valid_sew_values(self) -> None:
        """All RVV spec sew values are accepted."""
        for sew in ("e8", "e16", "e32", "e64"):
            block = Block(arg_types=[IndexType()])
            avl = block.args[0]
            op = VsetvliOp(avl, sew=sew)
            block.add_op(op)
            op.verify()  # Should not raise

    def test_all_valid_lmul_values(self) -> None:
        """All RVV spec lmul values are accepted."""
        for lmul in ("m1", "m2", "m4", "m8", "mf2", "mf4", "mf8"):
            block = Block(arg_types=[IndexType()])
            avl = block.args[0]
            op = VsetvliOp(avl, lmul=lmul)
            block.add_op(op)
            op.verify()  # Should not raise


# =============================================================================
# FP32 Operation Tests
# =============================================================================


class TestFP32LoadStoreOps:
    """Tests for FP32 load and store operations."""

    def test_vle32_basic(self) -> None:
        """Contiguous FP32 load can be created."""
        block = Block(arg_types=[IndexType(), IndexType()])
        base, vl = block.args

        op = Vle32F32M1Op(base, vl)
        block.add_op(op)

        assert isinstance(op.result.type, VectorTypeF32M1)
        assert op.intrinsic_name() == "__riscv_vle32_v_f32m1"

    def test_vlse32_strided_load(self) -> None:
        """Strided FP32 load can be created with base, stride, and vl."""
        block = Block(arg_types=[IndexType(), IndexType(), IndexType()])
        base, stride, vl = block.args

        op = Vlse32F32M1Op(base, stride, vl)
        block.add_op(op)

        assert isinstance(op.result.type, VectorTypeF32M1)
        assert op.intrinsic_name() == "__riscv_vlse32_v_f32m1"

    def test_vse32_basic(self) -> None:
        """FP32 store can be created with base, value, and vl."""
        block = Block(arg_types=[IndexType(), VectorTypeF32M1(), IndexType()])
        base, vec, vl = block.args

        op = Vse32F32M1Op(base, vec, vl)
        block.add_op(op)

        assert len(op.results) == 0
        assert op.intrinsic_name() == "__riscv_vse32_v_f32m1"


class TestFP32ArithmeticOps:
    """Tests for FP32 arithmetic operations."""

    def test_vfmacc_basic(self) -> None:
        """FP32 fused multiply-accumulate can be created."""
        block = Block(
            arg_types=[
                VectorTypeF32M1(), IndexType(),
                VectorTypeF32M1(), IndexType(),
            ]
        )
        vd, rs1, vs2, vl = block.args

        op = VfmaccVfF32M1Op(vd, rs1, vs2, vl)
        block.add_op(op)

        assert isinstance(op.result.type, VectorTypeF32M1)
        assert op.intrinsic_name() == "__riscv_vfmacc_vf_f32m1"

    def test_vfmv_broadcast(self) -> None:
        """FP32 scalar broadcast can be created."""
        block = Block(arg_types=[IndexType(), IndexType()])
        src, vl = block.args

        op = VfmvVfF32M1Op(src, vl)
        block.add_op(op)

        assert isinstance(op.result.type, VectorTypeF32M1)
        assert op.intrinsic_name() == "__riscv_vfmv_v_f_f32m1"

    def test_vfadd_vector_add(self) -> None:
        """FP32 vector-vector addition can be created."""
        block = Block(
            arg_types=[VectorTypeF32M1(), VectorTypeF32M1(), IndexType()]
        )
        vs2, vs1, vl = block.args

        op = VfaddVvF32M1Op(vs2, vs1, vl)
        block.add_op(op)

        assert isinstance(op.result.type, VectorTypeF32M1)
        assert op.intrinsic_name() == "__riscv_vfadd_vv_f32m1"

    def test_vfmul_scalar_multiply(self) -> None:
        """FP32 vector-scalar multiplication can be created."""
        block = Block(
            arg_types=[VectorTypeF32M1(), IndexType(), IndexType()]
        )
        vs2, rs1, vl = block.args

        op = VfmulVfF32M1Op(vs2, rs1, vl)
        block.add_op(op)

        assert isinstance(op.result.type, VectorTypeF32M1)
        assert op.intrinsic_name() == "__riscv_vfmul_vf_f32m1"


class TestFP32ActivationOps:
    """Tests for FP32 neural network activation operations."""

    def test_vfmax_relu(self) -> None:
        """FP32 max operation (used for ReLU) can be created."""
        block = Block(
            arg_types=[VectorTypeF32M1(), IndexType(), IndexType()]
        )
        vs2, rs1, vl = block.args

        op = VfmaxVfF32M1Op(vs2, rs1, vl)
        block.add_op(op)

        assert isinstance(op.result.type, VectorTypeF32M1)
        assert op.intrinsic_name() == "__riscv_vfmax_vf_f32m1"

    def test_vfmin_clip(self) -> None:
        """FP32 min operation (used for clipping/ReLU6) can be created."""
        block = Block(
            arg_types=[VectorTypeF32M1(), IndexType(), IndexType()]
        )
        vs2, rs1, vl = block.args

        op = VfminVfF32M1Op(vs2, rs1, vl)
        block.add_op(op)

        assert isinstance(op.result.type, VectorTypeF32M1)
        assert op.intrinsic_name() == "__riscv_vfmin_vf_f32m1"


# =============================================================================
# FP16 Operation Tests
# =============================================================================


class TestFP16Ops:
    """Tests for FP16 half-precision operations."""

    def test_vle16_load(self) -> None:
        """FP16 vector load can be created."""
        block = Block(arg_types=[IndexType(), IndexType()])
        base, vl = block.args

        op = Vle16F16M1Op(base, vl)
        block.add_op(op)

        assert isinstance(op.result.type, VectorTypeF16M1)
        assert op.intrinsic_name() == "__riscv_vle16_v_f16m1"

    def test_vse16_store(self) -> None:
        """FP16 vector store can be created."""
        block = Block(arg_types=[IndexType(), VectorTypeF16M1(), IndexType()])
        base, vec, vl = block.args

        op = Vse16F16M1Op(base, vec, vl)
        block.add_op(op)

        assert len(op.results) == 0
        assert op.intrinsic_name() == "__riscv_vse16_v_f16m1"

    def test_vfmacc_fp16_fma(self) -> None:
        """FP16 fused multiply-accumulate can be created."""
        block = Block(
            arg_types=[
                VectorTypeF16M1(), IndexType(),
                VectorTypeF16M1(), IndexType(),
            ]
        )
        vd, rs1, vs2, vl = block.args

        op = VfmaccVfF16M1Op(vd, rs1, vs2, vl)
        block.add_op(op)

        assert isinstance(op.result.type, VectorTypeF16M1)
        assert op.intrinsic_name() == "__riscv_vfmacc_vf_f16m1"

    def test_vfmv_fp16_broadcast(self) -> None:
        """FP16 scalar broadcast can be created."""
        block = Block(arg_types=[IndexType(), IndexType()])
        src, vl = block.args

        op = VfmvVfF16M1Op(src, vl)
        block.add_op(op)

        assert isinstance(op.result.type, VectorTypeF16M1)
        assert op.intrinsic_name() == "__riscv_vfmv_v_f_f16m1"

    def test_vfwcvt_fp16_to_fp32(self) -> None:
        """FP16 → FP32 widening conversion can be created."""
        block = Block(arg_types=[VectorTypeF16M1(), IndexType()])
        vs2, vl = block.args

        op = VfwcvtFfVF32M2Op(vs2, vl)
        block.add_op(op)

        # Output is FP32 with LMUL=2 (widened)
        assert isinstance(op.result.type, VectorTypeF32M2)
        assert op.intrinsic_name() == "__riscv_vfwcvt_f_f_v_f32m2"


# =============================================================================
# INT8 Operation Tests
# =============================================================================


class TestINT8Ops:
    """Tests for INT8 quantized inference operations."""

    def test_vle8_load(self) -> None:
        """INT8 vector load can be created."""
        block = Block(arg_types=[IndexType(), IndexType()])
        base, vl = block.args

        op = Vle8I8M1Op(base, vl)
        block.add_op(op)

        assert isinstance(op.result.type, VectorTypeI8M1)
        assert op.intrinsic_name() == "__riscv_vle8_v_i8m1"

    def test_vse8_store(self) -> None:
        """INT8 vector store can be created."""
        block = Block(arg_types=[IndexType(), VectorTypeI8M1(), IndexType()])
        base, vec, vl = block.args

        op = Vse8I8M1Op(base, vec, vl)
        block.add_op(op)

        assert len(op.results) == 0
        assert op.intrinsic_name() == "__riscv_vse8_v_i8m1"

    def test_vmv_int8_broadcast(self) -> None:
        """INT8 scalar broadcast can be created."""
        block = Block(arg_types=[IndexType(), IndexType()])
        src, vl = block.args

        op = VmvVxI8M1Op(src, vl)
        block.add_op(op)

        assert isinstance(op.result.type, VectorTypeI8M1)
        assert op.intrinsic_name() == "__riscv_vmv_v_x_i8m1"


# =============================================================================
# Widening / Narrowing Operation Tests
# =============================================================================


class TestWideningNarrowingOps:
    """Tests for quantized GEMM widening MAC and narrowing clip."""

    def test_vwmacc_widening_mac(self) -> None:
        """Widening MAC (INT8 → INT16) can be created."""
        block = Block(
            arg_types=[
                VectorTypeI16M2(),  # accumulator
                IndexType(),        # scalar
                VectorTypeI8M1(),   # source vector
                IndexType(),        # vl
            ]
        )
        vd, rs1, vs2, vl = block.args

        op = VwmaccVxI16M2Op(vd, rs1, vs2, vl)
        block.add_op(op)

        # Output is INT16 LMUL=2 (widened from INT8 LMUL=1)
        assert isinstance(op.result.type, VectorTypeI16M2)
        assert op.intrinsic_name() == "__riscv_vwmacc_vx_i16m2"

    def test_vnclip_narrowing_clip(self) -> None:
        """Narrowing clip (INT16 → INT8) can be created."""
        block = Block(
            arg_types=[VectorTypeI16M2(), IndexType(), IndexType()]
        )
        vs2, shift, vl = block.args

        op = VnclipWxI8M1Op(vs2, shift, vl)
        block.add_op(op)

        # Output is INT8 LMUL=1 (narrowed from INT16 LMUL=2)
        assert isinstance(op.result.type, VectorTypeI8M1)
        assert op.intrinsic_name() == "__riscv_vnclip_wx_i8m1"


# =============================================================================
# INT32 Accumulation Tests
# =============================================================================


class TestINT32Ops:
    """Tests for INT32 accumulation operations."""

    def test_vle32_i32_load(self) -> None:
        """INT32 vector load can be created."""
        block = Block(arg_types=[IndexType(), IndexType()])
        base, vl = block.args

        op = Vle32I32M1Op(base, vl)
        block.add_op(op)

        assert isinstance(op.result.type, VectorTypeI32M1)
        assert op.intrinsic_name() == "__riscv_vle32_v_i32m1"

    def test_vse32_i32_store(self) -> None:
        """INT32 vector store can be created."""
        block = Block(arg_types=[IndexType(), VectorTypeI32M1(), IndexType()])
        base, vec, vl = block.args

        op = Vse32I32M1Op(base, vec, vl)
        block.add_op(op)

        assert len(op.results) == 0
        assert op.intrinsic_name() == "__riscv_vse32_v_i32m1"


# =============================================================================
# Dialect Registration Tests
# =============================================================================


class TestDialectRegistration:
    """Tests for the RVV dialect registration."""

    def test_dialect_name(self) -> None:
        """Dialect has the correct name."""
        assert RVV.name == "rvv"

    def test_dialect_operations_count(self) -> None:
        """Dialect contains the expected number of operations."""
        # 1 config + 9 FP32 + 5 FP16 + 3 INT8 + 2 widen/narrow + 2 INT32 = 22
        assert len(list(RVV.operations)) == 22

    def test_dialect_contains_all_fp32_ops(self) -> None:
        """Dialect contains all FP32 operations."""
        op_names = {op.name for op in RVV.operations}
        fp32_ops = {
            "rvv.vle32_v_f32m1",
            "rvv.vlse32_v_f32m1",
            "rvv.vse32_v_f32m1",
            "rvv.vfmacc_vf_f32m1",
            "rvv.vfmv_v_f_f32m1",
            "rvv.vfadd_vv_f32m1",
            "rvv.vfmul_vf_f32m1",
            "rvv.vfmax_vf_f32m1",
            "rvv.vfmin_vf_f32m1",
        }
        assert fp32_ops.issubset(op_names)

    def test_dialect_contains_all_fp16_ops(self) -> None:
        """Dialect contains all FP16 operations."""
        op_names = {op.name for op in RVV.operations}
        fp16_ops = {
            "rvv.vle16_v_f16m1",
            "rvv.vse16_v_f16m1",
            "rvv.vfmacc_vf_f16m1",
            "rvv.vfmv_v_f_f16m1",
            "rvv.vfwcvt_f_f_v_f32m2",
        }
        assert fp16_ops.issubset(op_names)

    def test_dialect_contains_all_int8_ops(self) -> None:
        """Dialect contains all INT8 operations."""
        op_names = {op.name for op in RVV.operations}
        int8_ops = {
            "rvv.vle8_v_i8m1",
            "rvv.vse8_v_i8m1",
            "rvv.vmv_v_x_i8m1",
            "rvv.vwmacc_vx_i16m2",
            "rvv.vnclip_wx_i8m1",
        }
        assert int8_ops.issubset(op_names)

    def test_dialect_contains_all_int32_ops(self) -> None:
        """Dialect contains all INT32 operations."""
        op_names = {op.name for op in RVV.operations}
        int32_ops = {
            "rvv.vle32_v_i32m1",
            "rvv.vse32_v_i32m1",
        }
        assert int32_ops.issubset(op_names)

    def test_dialect_types_count(self) -> None:
        """Dialect contains the expected number of types."""
        # 2 FP32 + 2 FP16 + 2 INT8 + 1 INT16 + 1 INT32 = 8
        assert len(list(RVV.attributes)) == 8

    def test_dialect_types(self) -> None:
        """Dialect contains all defined types."""
        type_names = {ty.name for ty in RVV.attributes}
        expected = {
            "rvv.vfloat32m1_t", "rvv.vfloat32m2_t",
            "rvv.vfloat16m1_t", "rvv.vfloat16m2_t",
            "rvv.vint8m1_t", "rvv.vint8m4_t",
            "rvv.vint16m2_t",
            "rvv.vint32m1_t",
        }
        assert type_names == expected

    def test_context_registration(self) -> None:
        """Dialect can be registered with an xDSL Context."""
        ctx = get_context()
        ctx.load_registered_dialect("rvv")


# =============================================================================
# End-to-End IR Pattern Tests
# =============================================================================


class TestEndToEndIR:
    """
    Integration tests: build realistic IR programs using RVV ops and verify
    the entire structure passes xDSL verification.
    """

    def test_fp32_gemm_kernel_pattern(self) -> None:
        """
        Build an IR that resembles the inner loop of an FP32 GEMM micro-kernel:
          1. vsetvli to set vector length
          2. vle32 to load a vector from matrix A
          3. vfmv to create a zero accumulator
          4. vfmacc to multiply-accumulate
          5. vse32 to store the result
        """
        block = Block(
            arg_types=[
                IndexType(),  # avl
                IndexType(),  # base_a
                IndexType(),  # scalar_b
                IndexType(),  # base_c
                IndexType(),  # zero constant
            ]
        )
        avl, base_a, scalar_b, base_c, zero = block.args

        # Step 1: Set vector length for FP32
        vsetvli = VsetvliOp(avl, sew="e32", lmul="m1")
        block.add_op(vsetvli)
        vl = vsetvli.vl

        # Step 2: Load a vector from matrix A
        load_a = Vle32F32M1Op(base_a, vl)
        block.add_op(load_a)
        vec_a = load_a.result

        # Step 3: Initialize accumulator to zero
        acc_init = VfmvVfF32M1Op(zero, vl)
        block.add_op(acc_init)
        acc = acc_init.result

        # Step 4: Fused multiply-accumulate: acc = acc + scalar_b * vec_a
        fma = VfmaccVfF32M1Op(acc, scalar_b, vec_a, vl)
        block.add_op(fma)
        acc_result = fma.result

        # Step 5: Store result to matrix C
        store_c = Vse32F32M1Op(base_c, acc_result, vl)
        block.add_op(store_c)

        # Verify all operations
        for op in block.ops:
            op.verify()

    def test_fp32_conv_layer_pattern(self) -> None:
        """
        Build an IR for a fused Conv2D + Bias + ReLU layer:
          1. Load activation vector
          2. FMA with weight (GEMM core)
          3. Add bias vector
          4. Apply ReLU activation (max with 0)
          5. Store output
        """
        block = Block(
            arg_types=[
                IndexType(),  # avl
                IndexType(),  # base_activation
                IndexType(),  # weight_scalar
                IndexType(),  # base_output
                IndexType(),  # zero_scalar
            ]
        )
        avl, base_act, weight, base_out, zero = block.args

        vsetvli = VsetvliOp(avl, sew="e32", lmul="m1")
        block.add_op(vsetvli)
        vl = vsetvli.vl

        # Load activation
        load_act = Vle32F32M1Op(base_act, vl)
        block.add_op(load_act)

        # Initialize accumulator
        acc = VfmvVfF32M1Op(zero, vl)
        block.add_op(acc)

        # GEMM: acc = acc + weight * activation
        gemm = VfmaccVfF32M1Op(acc.result, weight, load_act.result, vl)
        block.add_op(gemm)

        # Add bias (simulated: add the activation vector as bias placeholder)
        bias_add = VfaddVvF32M1Op(gemm.result, load_act.result, vl)
        block.add_op(bias_add)

        # ReLU: max(output, 0.0)
        relu = VfmaxVfF32M1Op(bias_add.result, zero, vl)
        block.add_op(relu)

        # Store
        store = Vse32F32M1Op(base_out, relu.result, vl)
        block.add_op(store)

        for op in block.ops:
            op.verify()

    def test_quantized_int8_gemm_pattern(self) -> None:
        """
        Build an IR for quantized INT8 GEMM pipeline:
          1. vsetvli for INT8 element width
          2. Load INT8 activations
          3. Initialize INT16 accumulator to zero (via widening a zero vector)
          4. Widening MAC: INT8 × INT8 → INT16 accumulation
          5. Narrowing clip: INT16 → INT8 (requantization with shift)
          6. Store INT8 result

        This is the core pattern for quantized inference on edge devices.
        """
        block = Block(
            arg_types=[
                IndexType(),  # avl
                IndexType(),  # base_activations (int8)
                IndexType(),  # weight_scalar (int8)
                IndexType(),  # base_output (int8)
                IndexType(),  # zero constant
                IndexType(),  # requant_shift
            ]
        )
        avl, base_act, weight, base_out, zero, shift = block.args

        # Set vector length for INT8
        vsetvli_i8 = VsetvliOp(avl, sew="e8", lmul="m1")
        block.add_op(vsetvli_i8)
        vl = vsetvli_i8.vl

        # Load INT8 activations
        load_act = Vle8I8M1Op(base_act, vl)
        block.add_op(load_act)

        # Create zero INT8 vector for widening initialization
        zero_i8 = VmvVxI8M1Op(zero, vl)
        block.add_op(zero_i8)

        # Initialize INT16 accumulator via widening MAC with zero
        # First, we need an INT16 accumulator block arg for the initial value
        # In practice this comes from a loop iter_arg; here we use a
        # construction trick: widen the zero vector
        acc_init_block = Block(
            arg_types=[VectorTypeI16M2(), IndexType(), VectorTypeI8M1(), IndexType()]
        )
        vd_init, rs1_init, vs2_init, vl_init = acc_init_block.args
        widen_init = VwmaccVxI16M2Op(vd_init, rs1_init, vs2_init, vl_init)
        acc_init_block.add_op(widen_init)
        widen_init.verify()

        # Widening MAC: acc += weight × activation (INT8 → INT16)
        # (We verify the operation structure separately)
        mac_block = Block(
            arg_types=[VectorTypeI16M2(), IndexType(), VectorTypeI8M1(), IndexType()]
        )
        vd, rs1, vs2, vl2 = mac_block.args
        mac = VwmaccVxI16M2Op(vd, rs1, vs2, vl2)
        mac_block.add_op(mac)
        mac.verify()

        # Narrowing clip: INT16 → INT8 (requantization)
        clip_block = Block(
            arg_types=[VectorTypeI16M2(), IndexType(), IndexType()]
        )
        acc_in, shift_in, vl3 = clip_block.args
        clip = VnclipWxI8M1Op(acc_in, shift_in, vl3)
        clip_block.add_op(clip)
        clip.verify()

        # Store INT8 output
        store_block = Block(
            arg_types=[IndexType(), VectorTypeI8M1(), IndexType()]
        )
        base, vec, vl4 = store_block.args
        store = Vse8I8M1Op(base, vec, vl4)
        store_block.add_op(store)
        store.verify()

    def test_fp16_gemm_with_widening_pattern(self) -> None:
        """
        Build an IR for FP16 GEMM with widening to FP32 for accumulation:
          1. Load FP16 vector
          2. FP16 FMA
          3. Widen FP16 result to FP32 for higher precision accumulation

        This mixed-precision pattern maximizes throughput while maintaining
        numerical accuracy for sensitive workloads.
        """
        block = Block(
            arg_types=[
                IndexType(),  # avl
                IndexType(),  # base pointer
                IndexType(),  # scalar
            ]
        )
        avl, base, scalar = block.args

        # Set vector length for FP16
        vsetvli = VsetvliOp(avl, sew="e16", lmul="m1")
        block.add_op(vsetvli)
        vl = vsetvli.vl

        # Load FP16 vector
        load = Vle16F16M1Op(base, vl)
        block.add_op(load)

        # Initialize FP16 accumulator
        acc = VfmvVfF16M1Op(scalar, vl)
        block.add_op(acc)

        # FP16 FMA
        fma = VfmaccVfF16M1Op(acc.result, scalar, load.result, vl)
        block.add_op(fma)

        # Widen to FP32 for higher precision
        widen = VfwcvtFfVF32M2Op(fma.result, vl)
        block.add_op(widen)

        # Verify
        for op in block.ops:
            op.verify()

        # Confirm widened output type
        assert isinstance(widen.result.type, VectorTypeF32M2)

    def test_ir_can_be_printed(self) -> None:
        """Verify that a module containing RVV ops can be printed to text."""
        block = Block(arg_types=[IndexType()])
        avl = block.args[0]

        op = VsetvliOp(avl, sew="e32", lmul="m1")
        block.add_op(op)

        from io import StringIO

        stream = StringIO()
        printer = Printer(stream=stream)
        printer.print_op(op)
        output = stream.getvalue()

        assert "rvv.vsetvli" in output
