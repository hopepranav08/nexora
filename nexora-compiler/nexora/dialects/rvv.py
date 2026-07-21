"""
Nexora RVV (RISC-V Vector) Dialect — Multi-Precision Edition.

Custom xDSL dialect that models RISC-V Vector extension intrinsics as
first-class MLIR IR operations. These operations are designed to be lowered
to EmitC `call_opaque` nodes that emit C code containing RVV intrinsic
function calls (e.g., `__riscv_vfmacc_vf_f32m1`).

This dialect operates at a *higher* level than xDSL's built-in `riscv`
dialect. The built-in dialect models assembly-level RISC-V instructions
with register types. Our RVV dialect models the *C intrinsic API* defined
by the RISC-V Vector Extension Intrinsic specification, using opaque vector
types (vfloat32m1_t, vint8m1_t, etc.) that map directly to C type names.

This design choice is intentional: our compiler pipeline emits portable C
code with RVV intrinsics (not raw assembly), allowing the downstream C
compiler (GCC/Clang) to handle register allocation and instruction scheduling.

Supported precisions (for quantization-from-the-beginning strategy):
    - FP32: Full-precision inference and training reference
    - FP16: Half-precision for power-efficient inference
    - INT8: Quantized inference for maximum performance-per-watt
    - INT16: Intermediate precision for widening accumulation (INT8 × INT8)
    - INT32: Accumulation precision for quantized GEMM outputs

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
# FP32 Vector Types
# =============================================================================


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
    Also serves as the widening target for FP16 → FP32 conversions.
    """

    name = "rvv.vfloat32m2_t"

    def print_parameters(self, printer: Printer) -> None:
        pass

    @classmethod
    def parse_parameters(cls, parser: Parser) -> tuple[()]:
        return ()


# =============================================================================
# FP16 Vector Types
# =============================================================================


@irdl_attr_definition
class VectorTypeF16M1(ParametrizedAttribute, TypeAttribute):
    """
    Models the C type `vfloat16m1_t` — a RISC-V vector register group
    containing 16-bit floating-point elements with LMUL=1.

    The number of elements is VLEN/16 (twice as many as f32m1).
    For a 256-bit VLEN processor, this holds 16 × f16 elements.
    For a 128-bit VLEN processor, this holds 8 × f16 elements.

    FP16 inference offers ~2× throughput over FP32 with acceptable
    accuracy loss for most edge AI workloads.
    """

    name = "rvv.vfloat16m1_t"

    def print_parameters(self, printer: Printer) -> None:
        pass

    @classmethod
    def parse_parameters(cls, parser: Parser) -> tuple[()]:
        return ()


@irdl_attr_definition
class VectorTypeF16M2(ParametrizedAttribute, TypeAttribute):
    """
    Models the C type `vfloat16m2_t` — FP16 with LMUL=2.

    Uses 2 vector registers for higher throughput FP16 operations.
    """

    name = "rvv.vfloat16m2_t"

    def print_parameters(self, printer: Printer) -> None:
        pass

    @classmethod
    def parse_parameters(cls, parser: Parser) -> tuple[()]:
        return ()


# =============================================================================
# INT8 Vector Types
# =============================================================================


@irdl_attr_definition
class VectorTypeI8M1(ParametrizedAttribute, TypeAttribute):
    """
    Models the C type `vint8m1_t` — a RISC-V vector register group
    containing 8-bit signed integer elements with LMUL=1.

    The number of elements is VLEN/8 (4× as many as f32m1).
    For a 256-bit VLEN processor, this holds 32 × i8 elements.
    For a 128-bit VLEN processor, this holds 16 × i8 elements.

    INT8 is the primary precision for quantized inference, offering
    maximum throughput and minimal power consumption on edge devices.
    """

    name = "rvv.vint8m1_t"

    def print_parameters(self, printer: Printer) -> None:
        pass

    @classmethod
    def parse_parameters(cls, parser: Parser) -> tuple[()]:
        return ()


@irdl_attr_definition
class VectorTypeI8M4(ParametrizedAttribute, TypeAttribute):
    """
    Models the C type `vint8m4_t` — INT8 with LMUL=4.

    Uses 4 vector registers. Common for INT8 workloads where the
    element count per register is already high and we want to process
    large tiles in a single instruction.
    """

    name = "rvv.vint8m4_t"

    def print_parameters(self, printer: Printer) -> None:
        pass

    @classmethod
    def parse_parameters(cls, parser: Parser) -> tuple[()]:
        return ()


# =============================================================================
# INT16 Vector Types (widening target for INT8 operations)
# =============================================================================


@irdl_attr_definition
class VectorTypeI16M2(ParametrizedAttribute, TypeAttribute):
    """
    Models the C type `vint16m2_t` — a RISC-V vector register group
    containing 16-bit signed integer elements with LMUL=2.

    This is the natural widening target for INT8 × INT8 multiply-accumulate:
    vint8m1_t (LMUL=1) × vint8m1_t → vint16m2_t (LMUL=2, doubled width).

    The element count matches the source vint8m1_t, ensuring 1:1
    correspondence between input and widened output elements.
    """

    name = "rvv.vint16m2_t"

    def print_parameters(self, printer: Printer) -> None:
        pass

    @classmethod
    def parse_parameters(cls, parser: Parser) -> tuple[()]:
        return ()


# =============================================================================
# INT32 Vector Types (accumulation for quantized inference)
# =============================================================================


@irdl_attr_definition
class VectorTypeI32M1(ParametrizedAttribute, TypeAttribute):
    """
    Models the C type `vint32m1_t` — a RISC-V vector register group
    containing 32-bit signed integer elements with LMUL=1.

    Used as the accumulation type for quantized GEMM: INT8 multiply
    results are accumulated in INT32 to prevent overflow before
    requantization back to INT8 output.
    """

    name = "rvv.vint32m1_t"

    def print_parameters(self, printer: Printer) -> None:
        pass

    @classmethod
    def parse_parameters(cls, parser: Parser) -> tuple[()]:
        return ()


# =============================================================================
# Type Constraints
# =============================================================================

# Type constraint for any f32 vector type
AnyVF32 = AnyOf((BaseAttr(VectorTypeF32M1), BaseAttr(VectorTypeF32M2)))

# Type constraint for any f16 vector type
AnyVF16 = AnyOf((BaseAttr(VectorTypeF16M1), BaseAttr(VectorTypeF16M2)))

# Type constraint for any i8 vector type
AnyVI8 = AnyOf((BaseAttr(VectorTypeI8M1), BaseAttr(VectorTypeI8M4)))


# =============================================================================
# Configuration Operations
# =============================================================================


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


# =============================================================================
# FP32 Operations
# =============================================================================
#
# These operations form the foundation for full-precision GEMM micro-kernels
# and neural network inference. Each operation maps to one RVV C intrinsic.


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
class Vlse32F32M1Op(IRDLOperation):
    """
    Strided vector load: load 32-bit float elements with a byte stride.

    Maps to: `vfloat32m1_t __riscv_vlse32_v_f32m1(
                 const float *base, ptrdiff_t bstride, size_t vl)`

    Loads `vl` elements starting at `base`, advancing by `bstride` bytes
    between consecutive elements. Critical for loading matrix columns
    when the matrix is stored in row-major order (stride = row_length * 4).

    Example IR:
        %vec = rvv.vlse32_v_f32m1 %ptr, %stride, %vl : !rvv.vfloat32m1_t
    """

    name = "rvv.vlse32_v_f32m1"

    base = operand_def(IndexType)
    stride = operand_def(IndexType)
    vl = operand_def(IndexType)
    result = result_def(VectorTypeF32M1)

    traits = traits_def()

    def __init__(
        self,
        base: Attribute,
        stride: Attribute,
        vl: Attribute,
    ):
        super().__init__(
            operands=[base, stride, vl],
            result_types=[VectorTypeF32M1()],
        )

    def intrinsic_name(self) -> str:
        return "__riscv_vlse32_v_f32m1"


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


@irdl_op_definition
class VfaddVvF32M1Op(IRDLOperation):
    """
    Vector-vector floating-point addition: result[i] = vs2[i] + vs1[i]

    Maps to: `vfloat32m1_t __riscv_vfadd_vv_f32m1(
                 vfloat32m1_t vs2, vfloat32m1_t vs1, size_t vl)`

    Element-wise addition of two vectors. Used in neural networks for:
      - Bias addition after GEMM (add bias vector to each output row)
      - Residual connections (element-wise sum of skip connections)

    Example IR:
        %sum = rvv.vfadd_vv_f32m1 %a, %b, %vl : !rvv.vfloat32m1_t
    """

    name = "rvv.vfadd_vv_f32m1"

    vs2 = operand_def(VectorTypeF32M1)
    vs1 = operand_def(VectorTypeF32M1)
    vl = operand_def(IndexType)
    result = result_def(VectorTypeF32M1)

    traits = traits_def(Pure())

    def __init__(
        self,
        vs2: Attribute,
        vs1: Attribute,
        vl: Attribute,
    ):
        super().__init__(
            operands=[vs2, vs1, vl],
            result_types=[VectorTypeF32M1()],
        )

    def intrinsic_name(self) -> str:
        return "__riscv_vfadd_vv_f32m1"


@irdl_op_definition
class VfmulVfF32M1Op(IRDLOperation):
    """
    Vector-scalar floating-point multiplication: result[i] = vs2[i] * scalar

    Maps to: `vfloat32m1_t __riscv_vfmul_vf_f32m1(
                 vfloat32m1_t vs2, float rs1, size_t vl)`

    Multiplies every element of vs2 by the scalar rs1. Used in neural
    networks for:
      - Batch normalization (scale by learned gamma parameter)
      - Quantization scale factors (multiply by scale before clipping)

    Example IR:
        %scaled = rvv.vfmul_vf_f32m1 %vec, %scale, %vl : !rvv.vfloat32m1_t
    """

    name = "rvv.vfmul_vf_f32m1"

    vs2 = operand_def(VectorTypeF32M1)
    rs1 = operand_def(IndexType)  # scalar (lowered to float)
    vl = operand_def(IndexType)
    result = result_def(VectorTypeF32M1)

    traits = traits_def(Pure())

    def __init__(
        self,
        vs2: Attribute,
        rs1: Attribute,
        vl: Attribute,
    ):
        super().__init__(
            operands=[vs2, rs1, vl],
            result_types=[VectorTypeF32M1()],
        )

    def intrinsic_name(self) -> str:
        return "__riscv_vfmul_vf_f32m1"


@irdl_op_definition
class VfmaxVfF32M1Op(IRDLOperation):
    """
    Vector-scalar floating-point maximum: result[i] = max(vs2[i], scalar)

    Maps to: `vfloat32m1_t __riscv_vfmax_vf_f32m1(
                 vfloat32m1_t vs2, float rs1, size_t vl)`

    Computes the element-wise maximum of a vector and a scalar. This is
    the **primary operation for ReLU activation**:
        ReLU(x) = max(x, 0.0)

    By passing rs1 = 0.0, this implements ReLU in a single instruction
    with no branching — critical for real-time inference latency.

    Example IR:
        %relu = rvv.vfmax_vf_f32m1 %pre_activation, %zero, %vl
                : !rvv.vfloat32m1_t
    """

    name = "rvv.vfmax_vf_f32m1"

    vs2 = operand_def(VectorTypeF32M1)
    rs1 = operand_def(IndexType)  # scalar (lowered to float, typically 0.0)
    vl = operand_def(IndexType)
    result = result_def(VectorTypeF32M1)

    traits = traits_def(Pure())

    def __init__(
        self,
        vs2: Attribute,
        rs1: Attribute,
        vl: Attribute,
    ):
        super().__init__(
            operands=[vs2, rs1, vl],
            result_types=[VectorTypeF32M1()],
        )

    def intrinsic_name(self) -> str:
        return "__riscv_vfmax_vf_f32m1"


@irdl_op_definition
class VfminVfF32M1Op(IRDLOperation):
    """
    Vector-scalar floating-point minimum: result[i] = min(vs2[i], scalar)

    Maps to: `vfloat32m1_t __riscv_vfmin_vf_f32m1(
                 vfloat32m1_t vs2, float rs1, size_t vl)`

    Computes the element-wise minimum of a vector and a scalar. Used for:
      - ReLU6 upper bound: min(relu_output, 6.0)
      - Activation clipping: clamp outputs to a maximum value
      - Combined with vfmax for clamped activations:
            clamp(x, lo, hi) = min(max(x, lo), hi)

    Example IR:
        %clipped = rvv.vfmin_vf_f32m1 %relu_out, %six, %vl
                   : !rvv.vfloat32m1_t
    """

    name = "rvv.vfmin_vf_f32m1"

    vs2 = operand_def(VectorTypeF32M1)
    rs1 = operand_def(IndexType)  # scalar (lowered to float, e.g. 6.0)
    vl = operand_def(IndexType)
    result = result_def(VectorTypeF32M1)

    traits = traits_def(Pure())

    def __init__(
        self,
        vs2: Attribute,
        rs1: Attribute,
        vl: Attribute,
    ):
        super().__init__(
            operands=[vs2, rs1, vl],
            result_types=[VectorTypeF32M1()],
        )

    def intrinsic_name(self) -> str:
        return "__riscv_vfmin_vf_f32m1"


# =============================================================================
# FP16 Operations
# =============================================================================
#
# Half-precision operations for power-efficient inference. FP16 provides
# ~2× throughput over FP32 (twice the elements per vector register) while
# maintaining sufficient accuracy for most edge AI workloads.


@irdl_op_definition
class Vle16F16M1Op(IRDLOperation):
    """
    Vector load: load contiguous 16-bit float elements from memory.

    Maps to: `vfloat16m1_t __riscv_vle16_v_f16m1(const _Float16 *base, size_t vl)`

    Example IR:
        %vec = rvv.vle16_v_f16m1 %ptr, %vl : !rvv.vfloat16m1_t
    """

    name = "rvv.vle16_v_f16m1"

    base = operand_def(IndexType)
    vl = operand_def(IndexType)
    result = result_def(VectorTypeF16M1)

    traits = traits_def()

    def __init__(self, base: Attribute, vl: Attribute):
        super().__init__(
            operands=[base, vl],
            result_types=[VectorTypeF16M1()],
        )

    def intrinsic_name(self) -> str:
        return "__riscv_vle16_v_f16m1"


@irdl_op_definition
class Vse16F16M1Op(IRDLOperation):
    """
    Vector store: store contiguous 16-bit float elements to memory.

    Maps to: `void __riscv_vse16_v_f16m1(_Float16 *base, vfloat16m1_t value, size_t vl)`

    Example IR:
        rvv.vse16_v_f16m1 %ptr, %vec, %vl
    """

    name = "rvv.vse16_v_f16m1"

    base = operand_def(IndexType)
    value = operand_def(VectorTypeF16M1)
    vl = operand_def(IndexType)

    traits = traits_def()

    def __init__(self, base: Attribute, value: Attribute, vl: Attribute):
        super().__init__(
            operands=[base, value, vl],
            result_types=[],
        )

    def intrinsic_name(self) -> str:
        return "__riscv_vse16_v_f16m1"


@irdl_op_definition
class VfmaccVfF16M1Op(IRDLOperation):
    """
    FP16 vector fused multiply-accumulate: vd[i] = vd[i] + (scalar * vs2[i])

    Maps to: `vfloat16m1_t __riscv_vfmacc_vf_f16m1(
                 vfloat16m1_t vd, _Float16 rs1, vfloat16m1_t vs2, size_t vl)`

    The FP16 equivalent of the core GEMM FMA operation. Processes twice
    as many elements per instruction as FP32, enabling higher throughput
    on the same vector hardware.

    Example IR:
        %acc_new = rvv.vfmacc_vf_f16m1 %acc, %scalar, %src, %vl
                   : !rvv.vfloat16m1_t
    """

    name = "rvv.vfmacc_vf_f16m1"

    vd = operand_def(VectorTypeF16M1)
    rs1 = operand_def(IndexType)
    vs2 = operand_def(VectorTypeF16M1)
    vl = operand_def(IndexType)
    result = result_def(VectorTypeF16M1)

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
            result_types=[VectorTypeF16M1()],
        )

    def intrinsic_name(self) -> str:
        return "__riscv_vfmacc_vf_f16m1"


@irdl_op_definition
class VfmvVfF16M1Op(IRDLOperation):
    """
    FP16 vector broadcast: fill all vector elements with a scalar.

    Maps to: `vfloat16m1_t __riscv_vfmv_v_f_f16m1(_Float16 src, size_t vl)`

    Used to initialize FP16 accumulator vectors to zero before GEMM.

    Example IR:
        %zeros = rvv.vfmv_v_f_f16m1 %zero_val, %vl : !rvv.vfloat16m1_t
    """

    name = "rvv.vfmv_v_f_f16m1"

    src = operand_def(IndexType)
    vl = operand_def(IndexType)
    result = result_def(VectorTypeF16M1)

    traits = traits_def(Pure())

    def __init__(self, src: Attribute, vl: Attribute):
        super().__init__(
            operands=[src, vl],
            result_types=[VectorTypeF16M1()],
        )

    def intrinsic_name(self) -> str:
        return "__riscv_vfmv_v_f_f16m1"


@irdl_op_definition
class VfwcvtFfVF32M2Op(IRDLOperation):
    """
    Widening float conversion: FP16 → FP32.

    Maps to: `vfloat32m2_t __riscv_vfwcvt_f_f_v_f32m2(
                 vfloat16m1_t vs2, size_t vl)`

    Converts each FP16 element to FP32. The output has LMUL=2 because
    each element doubles in width (16-bit → 32-bit), so the total
    register occupancy doubles.

    Used in mixed-precision inference: compute in FP16 for throughput,
    widen to FP32 for accumulation accuracy, then narrow back to FP16
    for the next layer.

    Example IR:
        %wide = rvv.vfwcvt_f_f_v_f32m2 %f16_vec, %vl : !rvv.vfloat32m2_t
    """

    name = "rvv.vfwcvt_f_f_v_f32m2"

    vs2 = operand_def(VectorTypeF16M1)
    vl = operand_def(IndexType)
    result = result_def(VectorTypeF32M2)

    traits = traits_def(Pure())

    def __init__(self, vs2: Attribute, vl: Attribute):
        super().__init__(
            operands=[vs2, vl],
            result_types=[VectorTypeF32M2()],
        )

    def intrinsic_name(self) -> str:
        return "__riscv_vfwcvt_f_f_v_f32m2"


# =============================================================================
# INT8 Operations
# =============================================================================
#
# 8-bit integer operations for quantized inference. INT8 provides the
# highest throughput (4× elements per register vs FP32) and lowest power
# consumption, making it ideal for edge devices with sub-10W budgets.


@irdl_op_definition
class Vle8I8M1Op(IRDLOperation):
    """
    Vector load: load contiguous 8-bit signed integer elements from memory.

    Maps to: `vint8m1_t __riscv_vle8_v_i8m1(const int8_t *base, size_t vl)`

    Loads `vl` quantized weight or activation values from memory.

    Example IR:
        %vec = rvv.vle8_v_i8m1 %ptr, %vl : !rvv.vint8m1_t
    """

    name = "rvv.vle8_v_i8m1"

    base = operand_def(IndexType)
    vl = operand_def(IndexType)
    result = result_def(VectorTypeI8M1)

    traits = traits_def()

    def __init__(self, base: Attribute, vl: Attribute):
        super().__init__(
            operands=[base, vl],
            result_types=[VectorTypeI8M1()],
        )

    def intrinsic_name(self) -> str:
        return "__riscv_vle8_v_i8m1"


@irdl_op_definition
class Vse8I8M1Op(IRDLOperation):
    """
    Vector store: store contiguous 8-bit signed integer elements to memory.

    Maps to: `void __riscv_vse8_v_i8m1(int8_t *base, vint8m1_t value, size_t vl)`

    Stores quantized output values back to memory after requantization.

    Example IR:
        rvv.vse8_v_i8m1 %ptr, %vec, %vl
    """

    name = "rvv.vse8_v_i8m1"

    base = operand_def(IndexType)
    value = operand_def(VectorTypeI8M1)
    vl = operand_def(IndexType)

    traits = traits_def()

    def __init__(self, base: Attribute, value: Attribute, vl: Attribute):
        super().__init__(
            operands=[base, value, vl],
            result_types=[],
        )

    def intrinsic_name(self) -> str:
        return "__riscv_vse8_v_i8m1"


@irdl_op_definition
class VmvVxI8M1Op(IRDLOperation):
    """
    INT8 vector broadcast: fill all vector elements with an integer scalar.

    Maps to: `vint8m1_t __riscv_vmv_v_x_i8m1(int8_t src, size_t vl)`

    Used to initialize INT8 vectors, particularly for zero-initialization
    before quantized accumulation.

    Example IR:
        %zeros = rvv.vmv_v_x_i8m1 %zero_val, %vl : !rvv.vint8m1_t
    """

    name = "rvv.vmv_v_x_i8m1"

    src = operand_def(IndexType)
    vl = operand_def(IndexType)
    result = result_def(VectorTypeI8M1)

    traits = traits_def(Pure())

    def __init__(self, src: Attribute, vl: Attribute):
        super().__init__(
            operands=[src, vl],
            result_types=[VectorTypeI8M1()],
        )

    def intrinsic_name(self) -> str:
        return "__riscv_vmv_v_x_i8m1"


# =============================================================================
# Widening / Narrowing Operations (Quantized Inference Pipeline)
# =============================================================================
#
# Quantized GEMM requires widening multiply-accumulate (INT8 → INT16) to
# prevent overflow during dot-product accumulation, followed by narrowing
# (INT16 → INT8) for requantization before the next layer.
#
# Pipeline: load INT8 → widen MAC to INT16 → (optional: further accumulate
# to INT32) → requantize/narrow clip to INT8 → store INT8


@irdl_op_definition
class VwmaccVxI16M2Op(IRDLOperation):
    """
    Widening integer multiply-accumulate: vd[i] += vs2[i] * scalar

    Maps to: `vint16m2_t __riscv_vwmacc_vx_i16m2(
                 vint16m2_t vd, int8_t rs1, vint8m1_t vs2, size_t vl)`

    This is the **core operation for quantized GEMM micro-kernels**.
    It multiplies INT8 vector elements by an INT8 scalar and accumulates
    the result into an INT16 accumulator vector. The widening prevents
    overflow: INT8 × INT8 can produce values up to ±16384, which fits
    in INT16 (±32767).

    The LMUL doubles from m1 (input) to m2 (output) because each element
    doubles in width (8-bit → 16-bit).

    In a quantized GEMM micro-kernel:
      - rs1 is one quantized weight element from matrix B
      - vs2 is a vector of quantized activations from matrix A
      - vd accumulates the dot product across the k-dimension

    Example IR:
        %acc_new = rvv.vwmacc_vx_i16m2 %acc, %weight, %activation, %vl
                   : !rvv.vint16m2_t
    """

    name = "rvv.vwmacc_vx_i16m2"

    vd = operand_def(VectorTypeI16M2)   # accumulator (INT16, LMUL=2)
    rs1 = operand_def(IndexType)        # INT8 scalar (weight element)
    vs2 = operand_def(VectorTypeI8M1)   # INT8 source vector (activations)
    vl = operand_def(IndexType)
    result = result_def(VectorTypeI16M2)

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
            result_types=[VectorTypeI16M2()],
        )

    def intrinsic_name(self) -> str:
        return "__riscv_vwmacc_vx_i16m2"


@irdl_op_definition
class VnclipWxI8M1Op(IRDLOperation):
    """
    Narrowing clip: INT16 → INT8 with right shift and saturation.

    Maps to: `vint8m1_t __riscv_vnclip_wx_i8m1(
                 vint16m2_t vs2, size_t shift, size_t vl)`

    Shifts each INT16 element right by `shift` bits, then saturates
    and narrows the result to INT8 (clamping to [-128, 127]).

    This is the **requantization step** in quantized inference:
    after accumulating in INT16 (or INT32), the result must be
    scaled down and clipped back to INT8 for the next layer.

    The shift amount encodes the combined quantization scale factor
    of the current layer (computed during calibration).

    Example IR:
        %requantized = rvv.vnclip_wx_i8m1 %acc, %shift, %vl
                       : !rvv.vint8m1_t
    """

    name = "rvv.vnclip_wx_i8m1"

    vs2 = operand_def(VectorTypeI16M2)  # wide input (INT16, LMUL=2)
    shift = operand_def(IndexType)       # right shift amount
    vl = operand_def(IndexType)
    result = result_def(VectorTypeI8M1)  # narrowed output (INT8, LMUL=1)

    traits = traits_def(Pure())

    def __init__(self, vs2: Attribute, shift: Attribute, vl: Attribute):
        super().__init__(
            operands=[vs2, shift, vl],
            result_types=[VectorTypeI8M1()],
        )

    def intrinsic_name(self) -> str:
        return "__riscv_vnclip_wx_i8m1"


# =============================================================================
# INT32 Operations (Accumulation for Quantized GEMM)
# =============================================================================
#
# INT32 vectors serve as the final accumulation type for quantized
# inference. When INT8 × INT8 products are accumulated over large
# k-dimensions (e.g., k=512 in a BERT layer), INT16 accumulators
# may overflow. INT32 provides the necessary headroom.


@irdl_op_definition
class Vle32I32M1Op(IRDLOperation):
    """
    Vector load: load contiguous 32-bit signed integer elements.

    Maps to: `vint32m1_t __riscv_vle32_v_i32m1(const int32_t *base, size_t vl)`

    Used to load pre-computed bias values or partial accumulation
    results in quantized inference pipelines.

    Example IR:
        %vec = rvv.vle32_v_i32m1 %ptr, %vl : !rvv.vint32m1_t
    """

    name = "rvv.vle32_v_i32m1"

    base = operand_def(IndexType)
    vl = operand_def(IndexType)
    result = result_def(VectorTypeI32M1)

    traits = traits_def()

    def __init__(self, base: Attribute, vl: Attribute):
        super().__init__(
            operands=[base, vl],
            result_types=[VectorTypeI32M1()],
        )

    def intrinsic_name(self) -> str:
        return "__riscv_vle32_v_i32m1"


@irdl_op_definition
class Vse32I32M1Op(IRDLOperation):
    """
    Vector store: store contiguous 32-bit signed integer elements.

    Maps to: `void __riscv_vse32_v_i32m1(int32_t *base, vint32m1_t value, size_t vl)`

    Used to store INT32 accumulation results before requantization,
    or to write final output when the model's last layer uses INT32.

    Example IR:
        rvv.vse32_v_i32m1 %ptr, %vec, %vl
    """

    name = "rvv.vse32_v_i32m1"

    base = operand_def(IndexType)
    value = operand_def(VectorTypeI32M1)
    vl = operand_def(IndexType)

    traits = traits_def()

    def __init__(self, base: Attribute, value: Attribute, vl: Attribute):
        super().__init__(
            operands=[base, value, vl],
            result_types=[],
        )

    def intrinsic_name(self) -> str:
        return "__riscv_vse32_v_i32m1"


# =============================================================================
# Dialect Registration
# =============================================================================

RVV = Dialect(
    "rvv",
    [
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
        # Widening / narrowing (quantized pipeline)
        VwmaccVxI16M2Op,
        VnclipWxI8M1Op,
        # INT32 operations (accumulation)
        Vle32I32M1Op,
        Vse32I32M1Op,
    ],
    [
        # FP32 types
        VectorTypeF32M1,
        VectorTypeF32M2,
        # FP16 types
        VectorTypeF16M1,
        VectorTypeF16M2,
        # INT8 types
        VectorTypeI8M1,
        VectorTypeI8M4,
        # INT16 type (widening target)
        VectorTypeI16M2,
        # INT32 type (accumulation)
        VectorTypeI32M1,
    ],
)
