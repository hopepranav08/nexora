"""
Nexora RVV (RISC-V Vector) Dialect.

Custom xDSL dialect that models RISC-V Vector extension intrinsics as
first-class MLIR IR operations. These operations are designed to be lowered
to EmitC `call_opaque` nodes that emit C code containing RVV intrinsic
function calls (e.g., `__riscv_vfmacc_vf_f32m1`).

This dialect operates at a *higher* level than xDSL's built-in `riscv`
dialect. The built-in dialect models assembly-level RISC-V instructions
with register types. Our RVV dialect models the *C intrinsic API* defined
by the RISC-V Vector Extension Intrinsic specification, using opaque vector
types (vfloat32m1_t, etc.) that map directly to C type names.

This design choice is intentional: our compiler pipeline emits portable C
code with RVV intrinsics (not raw assembly), allowing the downstream C
compiler (GCC/Clang) to handle register allocation and instruction scheduling.

Reference:
    RISC-V Vector Extension Intrinsic Specification:
    https://github.com/riscv-non-isa/rvv-intrinsic-doc
"""

from __future__ import annotations

from xdsl.dialects.builtin import IndexType, StringAttr
from xdsl.ir import Attribute, Dialect, ParametrizedAttribute, TypeAttribute
from xdsl.irdl import (
    AnyOf,
    BaseAttr,
    IRDLOperation,
    irdl_attr_definition,
    irdl_op_definition,
    operand_def,
    prop_def,
    result_def,
    traits_def,
)
from xdsl.parser import Parser
from xdsl.printer import Printer
from xdsl.traits import Pure


# =============================================================================
# RVV Vector Types
# =============================================================================
#
# These types model the C vector types defined by the RVV intrinsic spec.
# Each type corresponds to a specific element type and LMUL grouping:
#
#   vfloat32m1_t  →  vector of f32, LMUL=1 (uses 1 vector register)
#   vfloat32m2_t  →  vector of f32, LMUL=2 (uses 2 vector registers)
#   vfloat16m1_t  →  vector of f16, LMUL=1
#   vint8m1_t     →  vector of i8,  LMUL=1
#
# The actual number of elements in a vector depends on the hardware's VLEN,
# which is why RVV code is "vector length agnostic" (VLA).


@irdl_attr_definition
class VectorTypeF32M1(ParametrizedAttribute, TypeAttribute):
    """
    Models the C type `vfloat32m1_t` — a RISC-V vector register group
    containing 32-bit floating-point elements with LMUL=1.

    The number of elements is VLEN/32, determined at runtime by the hardware.
    For a 256-bit VLEN processor, this holds 8 × f32 elements.
    For a 128-bit VLEN processor, this holds 4 × f32 elements.
    """

    name = "rvv.vfloat32m1_t"

    def print_parameters(self, printer: Printer) -> None:
        pass

    @classmethod
    def parse_parameters(cls, parser: Parser) -> tuple[()]:
        return ()


@irdl_attr_definition
class VectorTypeF32M2(ParametrizedAttribute, TypeAttribute):
    """
    Models the C type `vfloat32m2_t` — a RISC-V vector register group
    containing 32-bit floating-point elements with LMUL=2.

    Uses 2 vector registers, holding 2× as many elements as m1.
    """

    name = "rvv.vfloat32m2_t"

    def print_parameters(self, printer: Printer) -> None:
        pass

    @classmethod
    def parse_parameters(cls, parser: Parser) -> tuple[()]:
        return ()


# Type constraint for any f32 vector type
AnyVF32 = AnyOf((BaseAttr(VectorTypeF32M1), BaseAttr(VectorTypeF32M2)))


# =============================================================================
# RVV Operations
# =============================================================================
#
# Each operation models one RVV C intrinsic function. The operations carry
# the full semantic information needed to:
#   1. Verify type correctness in the IR
#   2. Lower to EmitC call_opaque nodes
#   3. Eventually emit correct C code
#
# Naming convention matches the RVV intrinsic spec:
#   __riscv_{op}_{type_suffix}
#   e.g., __riscv_vfmacc_vf_f32m1


@irdl_op_definition
class VsetvliOp(IRDLOperation):
    """
    Set the vector length for subsequent vector operations.

    Maps to: `size_t __riscv_vsetvl_e32m1(size_t avl)`

    Takes the "application vector length" (avl) — the number of elements
    the program wants to process — and returns the actual number of elements
    the hardware will process in one iteration. This may be less than avl
    if VLEN is smaller than requested.

    The sew (selected element width) and lmul (length multiplier) are
    encoded as properties, since they are compile-time constants that
    determine which C intrinsic to emit.

    Example IR:
        %vl = rvv.vsetvli %avl {sew = "e32", lmul = "m1"} : index
    """

    name = "rvv.vsetvli"

    avl = operand_def(IndexType)
    vl = result_def(IndexType)

    sew = prop_def(StringAttr)
    lmul = prop_def(StringAttr)

    traits = traits_def(Pure())

    def __init__(
        self,
        avl: Attribute,
        sew: str | StringAttr = "e32",
        lmul: str | StringAttr = "m1",
    ):
        if isinstance(sew, str):
            sew = StringAttr(sew)
        if isinstance(lmul, str):
            lmul = StringAttr(lmul)

        super().__init__(
            operands=[avl],
            result_types=[IndexType()],
            properties={"sew": sew, "lmul": lmul},
        )

    def verify_(self) -> None:
        valid_sew = {"e8", "e16", "e32", "e64"}
        valid_lmul = {"m1", "m2", "m4", "m8", "mf2", "mf4", "mf8"}

        if self.sew.data not in valid_sew:
            from xdsl.utils.exceptions import VerifyException

            raise VerifyException(
                f"Invalid sew '{self.sew.data}', expected one of {valid_sew}"
            )
        if self.lmul.data not in valid_lmul:
            from xdsl.utils.exceptions import VerifyException

            raise VerifyException(
                f"Invalid lmul '{self.lmul.data}', expected one of {valid_lmul}"
            )

    def intrinsic_name(self) -> str:
        """Return the C intrinsic function name for this vsetvli configuration."""
        return f"__riscv_vsetvl_{self.sew.data}{self.lmul.data}"


@irdl_op_definition
class Vle32F32M1Op(IRDLOperation):
    """
    Vector load: load contiguous 32-bit float elements from memory.

    Maps to: `vfloat32m1_t __riscv_vle32_v_f32m1(const float *base, size_t vl)`

    Loads `vl` elements starting at `base` into a vector register group.

    Example IR:
        %vec = rvv.vle32_v_f32m1 %ptr, %vl : !rvv.vfloat32m1_t
    """

    name = "rvv.vle32_v_f32m1"

    base = operand_def(IndexType)
    vl = operand_def(IndexType)
    result = result_def(VectorTypeF32M1)

    traits = traits_def()

    def __init__(
        self,
        base: Attribute,
        vl: Attribute,
    ):
        super().__init__(
            operands=[base, vl],
            result_types=[VectorTypeF32M1()],
        )

    def intrinsic_name(self) -> str:
        return "__riscv_vle32_v_f32m1"


@irdl_op_definition
class Vse32F32M1Op(IRDLOperation):
    """
    Vector store: store contiguous 32-bit float elements to memory.

    Maps to: `void __riscv_vse32_v_f32m1(float *base, vfloat32m1_t value, size_t vl)`

    Stores `vl` elements from vector register group to memory at `base`.

    Example IR:
        rvv.vse32_v_f32m1 %ptr, %vec, %vl
    """

    name = "rvv.vse32_v_f32m1"

    base = operand_def(IndexType)
    value = operand_def(VectorTypeF32M1)
    vl = operand_def(IndexType)

    traits = traits_def()

    def __init__(
        self,
        base: Attribute,
        value: Attribute,
        vl: Attribute,
    ):
        super().__init__(
            operands=[base, value, vl],
            result_types=[],
        )

    def intrinsic_name(self) -> str:
        return "__riscv_vse32_v_f32m1"


@irdl_op_definition
class VfmaccVfF32M1Op(IRDLOperation):
    """
    Vector fused multiply-accumulate: vd[i] = vd[i] + (scalar * vs2[i])

    Maps to: `vfloat32m1_t __riscv_vfmacc_vf_f32m1(
                 vfloat32m1_t vd, float rs1, vfloat32m1_t vs2, size_t vl)`

    This is the **critical operation** for GEMM micro-kernels. It performs
    element-wise fused multiply-accumulate where:
      - vd is the accumulator vector (both input and output)
      - rs1 is a scalar float broadcast to all lanes
      - vs2 is a source vector
      - vl controls how many elements are processed

    In a GEMM micro-kernel, this computes one column of the output tile:
    the scalar is one element of matrix B, and vs2 is a column of matrix A.

    Example IR:
        %acc_new = rvv.vfmacc_vf_f32m1 %acc, %scalar, %src, %vl
                   : !rvv.vfloat32m1_t
    """

    name = "rvv.vfmacc_vf_f32m1"

    vd = operand_def(VectorTypeF32M1)
    rs1 = operand_def(IndexType)  # scalar (passed as index, lowered to float*)
    vs2 = operand_def(VectorTypeF32M1)
    vl = operand_def(IndexType)
    result = result_def(VectorTypeF32M1)

    traits = traits_def(Pure())

    def __init__(
        self,
        vd: Attribute,
        rs1: Attribute,
        vs2: Attribute,
        vl: Attribute,
    ):
        super().__init__(
            operands=[vd, rs1, vs2, vl],
            result_types=[VectorTypeF32M1()],
        )

    def intrinsic_name(self) -> str:
        return "__riscv_vfmacc_vf_f32m1"


@irdl_op_definition
class VfmvVfF32M1Op(IRDLOperation):
    """
    Vector float move: broadcast a scalar float to all vector elements.

    Maps to: `vfloat32m1_t __riscv_vfmv_v_f_f32m1(float src, size_t vl)`

    Creates a vector where every element equals the scalar `src`.
    Used to initialize accumulator vectors to zero before GEMM computation.

    Example IR:
        %zeros = rvv.vfmv_v_f_f32m1 %zero_val, %vl : !rvv.vfloat32m1_t
    """

    name = "rvv.vfmv_v_f_f32m1"

    src = operand_def(IndexType)  # scalar value (lowered to float)
    vl = operand_def(IndexType)
    result = result_def(VectorTypeF32M1)

    traits = traits_def(Pure())

    def __init__(
        self,
        src: Attribute,
        vl: Attribute,
    ):
        super().__init__(
            operands=[src, vl],
            result_types=[VectorTypeF32M1()],
        )

    def intrinsic_name(self) -> str:
        return "__riscv_vfmv_v_f_f32m1"


# =============================================================================
# Dialect Registration
# =============================================================================

RVV = Dialect(
    "rvv",
    [
        VsetvliOp,
        Vle32F32M1Op,
        Vse32F32M1Op,
        VfmaccVfF32M1Op,
        VfmvVfF32M1Op,
    ],
    [
        VectorTypeF32M1,
        VectorTypeF32M2,
    ],
)
