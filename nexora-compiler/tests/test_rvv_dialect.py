"""
Tests for the Nexora RVV dialect.

These tests verify that every operation in our custom RVV dialect:
  1. Can be constructed with correct operand/result types
  2. Produces valid xDSL IR that passes verification
  3. Can be printed and inspected
  4. Rejects invalid configurations (negative tests)
"""

from __future__ import annotations

import pytest

from xdsl.builder import ImplicitBuilder
from xdsl.context import Context
from xdsl.dialects.arith import ConstantOp
from xdsl.dialects.builtin import IndexType, IntegerAttr, ModuleOp
from xdsl.dialects.func import FuncOp, ReturnOp
from xdsl.ir import Block, Region
from xdsl.printer import Printer
from xdsl.utils.exceptions import VerifyException

from nexora.dialects.rvv import (
    RVV,
    Vle32F32M1Op,
    VectorTypeF32M1,
    VectorTypeF32M2,
    VfmaccVfF32M1Op,
    VfmvVfF32M1Op,
    Vse32F32M1Op,
    VsetvliOp,
)


def get_context() -> Context:
    """Create an xDSL context with our RVV dialect registered."""
    ctx = Context()
    ctx.register_dialect("rvv", lambda: RVV)
    return ctx


class TestVectorTypes:
    """Tests for RVV vector type definitions."""

    def test_vfloat32m1_t_creation(self) -> None:
        """VectorTypeF32M1 can be instantiated and has correct name."""
        ty = VectorTypeF32M1()
        assert ty.name == "rvv.vfloat32m1_t"

    def test_vfloat32m2_t_creation(self) -> None:
        """VectorTypeF32M2 can be instantiated and has correct name."""
        ty = VectorTypeF32M2()
        assert ty.name == "rvv.vfloat32m2_t"

    def test_types_are_distinct(self) -> None:
        """m1 and m2 types must not be equal — they represent different LMUL."""
        m1 = VectorTypeF32M1()
        m2 = VectorTypeF32M2()
        assert type(m1) is not type(m2)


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


class TestVle32F32M1Op:
    """Tests for the vector load operation."""

    def test_basic_construction(self) -> None:
        """Vector load can be created with base pointer and vl."""
        block = Block(arg_types=[IndexType(), IndexType()])
        base, vl = block.args

        op = Vle32F32M1Op(base, vl)
        block.add_op(op)

        assert isinstance(op.result.type, VectorTypeF32M1)
        assert op.intrinsic_name() == "__riscv_vle32_v_f32m1"


class TestVse32F32M1Op:
    """Tests for the vector store operation."""

    def test_basic_construction(self) -> None:
        """Vector store can be created with base, value, and vl."""
        block = Block(arg_types=[IndexType(), VectorTypeF32M1(), IndexType()])
        base, vec, vl = block.args

        op = Vse32F32M1Op(base, vec, vl)
        block.add_op(op)

        assert len(op.results) == 0
        assert op.intrinsic_name() == "__riscv_vse32_v_f32m1"


class TestVfmaccVfF32M1Op:
    """Tests for the vector fused multiply-accumulate operation."""

    def test_basic_construction(self) -> None:
        """Vfmacc can be created with accumulator, scalar, source, and vl."""
        block = Block(
            arg_types=[
                VectorTypeF32M1(),  # vd (accumulator)
                IndexType(),  # rs1 (scalar)
                VectorTypeF32M1(),  # vs2 (source vector)
                IndexType(),  # vl
            ]
        )
        vd, rs1, vs2, vl = block.args

        op = VfmaccVfF32M1Op(vd, rs1, vs2, vl)
        block.add_op(op)

        assert isinstance(op.result.type, VectorTypeF32M1)
        assert op.intrinsic_name() == "__riscv_vfmacc_vf_f32m1"


class TestVfmvVfF32M1Op:
    """Tests for the vector float move (broadcast) operation."""

    def test_basic_construction(self) -> None:
        """Vfmv can broadcast a scalar to all vector lanes."""
        block = Block(arg_types=[IndexType(), IndexType()])
        src, vl = block.args

        op = VfmvVfF32M1Op(src, vl)
        block.add_op(op)

        assert isinstance(op.result.type, VectorTypeF32M1)
        assert op.intrinsic_name() == "__riscv_vfmv_v_f_f32m1"


class TestDialectRegistration:
    """Tests for the RVV dialect registration."""

    def test_dialect_name(self) -> None:
        """Dialect has the correct name."""
        assert RVV.name == "rvv"

    def test_dialect_operations(self) -> None:
        """Dialect contains all defined operations."""
        op_names = {op.name for op in RVV.operations}
        expected = {
            "rvv.vsetvli",
            "rvv.vle32_v_f32m1",
            "rvv.vse32_v_f32m1",
            "rvv.vfmacc_vf_f32m1",
            "rvv.vfmv_v_f_f32m1",
        }
        assert op_names == expected

    def test_dialect_types(self) -> None:
        """Dialect contains all defined types."""
        type_names = {ty.name for ty in RVV.attributes}
        expected = {
            "rvv.vfloat32m1_t",
            "rvv.vfloat32m2_t",
        }
        assert type_names == expected

    def test_context_registration(self) -> None:
        """Dialect can be registered with an xDSL Context."""
        ctx = get_context()
        # Verify we can load the dialect through the context
        ctx.load_registered_dialect("rvv")


class TestEndToEndIR:
    """
    Integration test: build a small IR program using RVV ops and verify
    the entire module passes xDSL verification.
    """

    def test_gemm_kernel_ir_structure(self) -> None:
        """
        Build an IR that resembles the inner loop of a GEMM micro-kernel:
          1. vsetvli to set vector length
          2. vle32 to load a vector from matrix A
          3. vfmv to create a zero accumulator
          4. vfmacc to multiply-accumulate
          5. vse32 to store the result

        This verifies that our ops can be chained together in a valid IR.
        """
        block = Block(
            arg_types=[
                IndexType(),  # avl (number of elements)
                IndexType(),  # base_a (pointer to matrix A)
                IndexType(),  # scalar_b (element from matrix B)
                IndexType(),  # base_c (pointer to output matrix C)
                IndexType(),  # zero constant (for vfmv)
            ]
        )
        avl, base_a, scalar_b, base_c, zero = block.args

        # Step 1: Set vector length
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

        # Verify all operations individually
        for op in block.ops:
            op.verify()

    def test_ir_can_be_printed(self) -> None:
        """Verify that a module containing RVV ops can be printed to text."""
        block = Block(arg_types=[IndexType()])
        avl = block.args[0]

        op = VsetvliOp(avl, sew="e32", lmul="m1")
        block.add_op(op)

        # The operation should be printable without errors
        from io import StringIO

        stream = StringIO()
        printer = Printer(stream=stream)
        printer.print_op(op)
        output = stream.getvalue()

        # The printed output should contain the operation name
        assert "rvv.vsetvli" in output
