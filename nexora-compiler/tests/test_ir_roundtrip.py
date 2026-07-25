"""
IR round-trip tests for the Nexora dialects.

Round-tripping is the fundamental correctness property of an MLIR dialect:
IR that is printed must parse back to an equivalent module, and reprinting
that module must produce byte-identical text. A dialect that cannot round-trip
cannot interoperate with `mlir-opt`/`mlir-translate`, cannot be file-tested,
and cannot be debugged by dumping IR to disk between passes — all of which
Phase 3's lowering pipeline depends on.

This suite exists because a whole class of defect was previously invisible:
the dialect tests built ops and called `op.verify()`, which checks operand
constraints but never exercises the printer or the parser. IR built with
`MemRefType(f32, [-1])` verified cleanly while printing as `memref<-1xf32>`,
which is not valid MLIR at all — `-1` is read as a *static* dimension of
size minus one. MLIR spells a dynamic dimension `?`, encoded as
`DYNAMIC_INDEX` (INT64_MIN), and xDSL's own parser rejects the `-1` form.

Every operation registered in either dialect is covered here, and
`test_every_registered_op_is_covered` fails if an op is added without a
round-trip case — so this coverage cannot silently rot.
"""

from __future__ import annotations

from collections.abc import Callable, Sequence
from io import StringIO

import pytest
from xdsl.context import Context
from xdsl.dialects.builtin import (
    DYNAMIC_INDEX,
    Builtin,
    IndexType,
    MemRefType,
    ModuleOp,
    f16,
    f32,
    i8,
    i16,
    i32,
)
from xdsl.dialects.func import Func, FuncOp, ReturnOp
from xdsl.ir import Attribute, Block, Operation, Region
from xdsl.parser import Parser
from xdsl.printer import Printer
from xdsl.utils.exceptions import ParseError

from nexora.dialects.gemmini import (
    AccumulatorAddrType,
    ComputeAccumulatedOp,
    ComputePreloadedOp,
    ConfigExOp,
    ConfigLdOp,
    ConfigStOp,
    DramAddrType,
    FenceOp,
    FlushOp,
    Gemmini,
    MvinOp,
    MvoutOp,
    PreloadOp,
    ScratchpadAddrType,
)
from nexora.dialects.rvv import (
    RVV,
    VectorTypeF16M1,
    VectorTypeF32M1,
    VectorTypeI8M1,
    VectorTypeI16M2,
    VectorTypeI32M1,
    VfaddVvF32M1Op,
    VfmaccVfF16M1Op,
    VfmaccVfF32M1Op,
    VfmaxVfF32M1Op,
    VfminVfF32M1Op,
    VfmulVfF32M1Op,
    VfmvVfF16M1Op,
    VfmvVfF32M1Op,
    VfwcvtFfVF32M2Op,
    Vle8I8M1Op,
    Vle16F16M1Op,
    Vle32F32M1Op,
    Vle32I32M1Op,
    Vlse32F32M1Op,
    VmvVxI8M1Op,
    VmvVxI16M2Op,
    VmvVxI32M1Op,
    VnclipWxI8M1Op,
    Vse8I8M1Op,
    Vse16F16M1Op,
    Vse32F32M1Op,
    Vse32I32M1Op,
    VsetvliOp,
    VwmaccVxI16M2Op,
)

# A one-dimensional memref with a dynamic extent — the shape our RVV base
# pointer operands take. Written via DYNAMIC_INDEX, never -1; see module
# docstring.
DYN = [DYNAMIC_INDEX]


def dyn_memref(elem_ty: Attribute) -> MemRefType:
    """`memref<?x{elem_ty}>` — a dynamically-sized 1-D buffer."""
    return MemRefType(elem_ty, DYN)


def make_context() -> Context:
    """
    A context with both Nexora dialects loaded and unregistered ops banned.

    `allow_unregistered=False` matters: with unregistered ops permitted, the
    parser would happily accept `"rvv.made_up_op"(...)` and the round-trip
    would pass without the dialect being consulted at all.
    """
    ctx = Context(allow_unregistered=False)
    ctx.load_dialect(Builtin)
    ctx.load_dialect(Func)
    ctx.load_dialect(RVV)
    ctx.load_dialect(Gemmini)
    return ctx


def print_module(module: ModuleOp) -> str:
    stream = StringIO()
    Printer(stream=stream).print_op(module)
    return stream.getvalue()


def wrap_in_function(
    name: str,
    arg_types: Sequence[Attribute],
    build: Callable[..., Operation],
) -> ModuleOp:
    """
    Build `func.func @name(arg_types) { <op>; return }` wrapped in a module.

    Ops are wrapped in a function because a bare op with block arguments has
    no parseable textual form — the arguments need somewhere to be declared.
    """
    block = Block(arg_types=list(arg_types))
    block.add_op(build(*block.args))
    block.add_op(ReturnOp())
    func = FuncOp.from_region(name, list(arg_types), [], Region([block]))
    return ModuleOp([func])


def assert_roundtrips(
    name: str,
    arg_types: Sequence[Attribute],
    build: Callable[..., Operation],
) -> str:
    """
    Assert that the built op survives print → parse → print unchanged.

    Returns the printed text so callers can make additional assertions on it.
    """
    module = wrap_in_function(name, arg_types, build)
    module.verify()

    printed = print_module(module)
    reparsed = Parser(make_context(), printed).parse_module()
    reparsed.verify()
    reprinted = print_module(reparsed)

    assert reprinted == printed, (
        f"{name} is not round-trip stable.\n"
        f"--- first print ---\n{printed}\n"
        f"--- after reparse ---\n{reprinted}"
    )
    return printed


# =============================================================================
# Per-operation round-trip cases
# =============================================================================
#
# Each case is (op_name, arg_types, build) where `build` receives the block
# arguments positionally and returns the op under test. `op_name` must match
# the dialect-registered name so coverage can be checked automatically.

RVVCase = tuple[str, list[Attribute], Callable[..., Operation]]

RVV_CASES: list[RVVCase] = [
    # -- Configuration --------------------------------------------------
    (
        "rvv.vsetvli",
        [IndexType()],
        lambda avl: VsetvliOp(avl, sew="e32", lmul="m1"),
    ),
    # -- FP32 -----------------------------------------------------------
    ("rvv.vle32_v_f32m1", [dyn_memref(f32), IndexType()], Vle32F32M1Op),
    (
        "rvv.vlse32_v_f32m1",
        [dyn_memref(f32), IndexType(), IndexType()],
        Vlse32F32M1Op,
    ),
    (
        "rvv.vse32_v_f32m1",
        [dyn_memref(f32), VectorTypeF32M1(), IndexType()],
        Vse32F32M1Op,
    ),
    (
        "rvv.vfmacc_vf_f32m1",
        [VectorTypeF32M1(), f32, VectorTypeF32M1(), IndexType()],
        VfmaccVfF32M1Op,
    ),
    ("rvv.vfmv_v_f_f32m1", [f32, IndexType()], VfmvVfF32M1Op),
    (
        "rvv.vfadd_vv_f32m1",
        [VectorTypeF32M1(), VectorTypeF32M1(), IndexType()],
        VfaddVvF32M1Op,
    ),
    (
        "rvv.vfmul_vf_f32m1",
        [VectorTypeF32M1(), f32, IndexType()],
        VfmulVfF32M1Op,
    ),
    (
        "rvv.vfmax_vf_f32m1",
        [VectorTypeF32M1(), f32, IndexType()],
        VfmaxVfF32M1Op,
    ),
    (
        "rvv.vfmin_vf_f32m1",
        [VectorTypeF32M1(), f32, IndexType()],
        VfminVfF32M1Op,
    ),
    # -- FP16 -----------------------------------------------------------
    ("rvv.vle16_v_f16m1", [dyn_memref(f16), IndexType()], Vle16F16M1Op),
    (
        "rvv.vse16_v_f16m1",
        [dyn_memref(f16), VectorTypeF16M1(), IndexType()],
        Vse16F16M1Op,
    ),
    (
        "rvv.vfmacc_vf_f16m1",
        [VectorTypeF16M1(), f16, VectorTypeF16M1(), IndexType()],
        VfmaccVfF16M1Op,
    ),
    ("rvv.vfmv_v_f_f16m1", [f16, IndexType()], VfmvVfF16M1Op),
    (
        "rvv.vfwcvt_f_f_v_f32m2",
        [VectorTypeF16M1(), IndexType()],
        VfwcvtFfVF32M2Op,
    ),
    # -- INT8 -----------------------------------------------------------
    ("rvv.vle8_v_i8m1", [dyn_memref(i8), IndexType()], Vle8I8M1Op),
    (
        "rvv.vse8_v_i8m1",
        [dyn_memref(i8), VectorTypeI8M1(), IndexType()],
        Vse8I8M1Op,
    ),
    ("rvv.vmv_v_x_i8m1", [i8, IndexType()], VmvVxI8M1Op),
    # -- Widening / narrowing (quantized pipeline) ----------------------
    ("rvv.vmv_v_x_i16m2", [i16, IndexType()], VmvVxI16M2Op),
    (
        "rvv.vwmacc_vx_i16m2",
        [VectorTypeI16M2(), i8, VectorTypeI8M1(), IndexType()],
        VwmaccVxI16M2Op,
    ),
    (
        "rvv.vnclip_wx_i8m1",
        [VectorTypeI16M2(), IndexType(), IndexType()],
        lambda vs2, shift, vl: VnclipWxI8M1Op(
            vs2, shift, vl, rounding_mode="rne"
        ),
    ),
    # -- INT32 ----------------------------------------------------------
    ("rvv.vle32_v_i32m1", [dyn_memref(i32), IndexType()], Vle32I32M1Op),
    (
        "rvv.vse32_v_i32m1",
        [dyn_memref(i32), VectorTypeI32M1(), IndexType()],
        Vse32I32M1Op,
    ),
    ("rvv.vmv_v_x_i32m1", [i32, IndexType()], VmvVxI32M1Op),
]

GEMMINI_CASES: list[RVVCase] = [
    (
        "gemmini.config_ex",
        [],
        lambda: ConfigExOp(
            dataflow="OS", activation="relu6", sys_shift=3, acc_shift=2
        ),
    ),
    ("gemmini.config_ld", [IndexType()], ConfigLdOp),
    ("gemmini.config_st", [IndexType()], ConfigStOp),
    (
        "gemmini.mvin",
        [DramAddrType(), ScratchpadAddrType()],
        lambda dram, spad: MvinOp(dram, spad, rows=16, cols=16),
    ),
    (
        "gemmini.mvout",
        [DramAddrType(), AccumulatorAddrType()],
        lambda dram, acc: MvoutOp(dram, acc, rows=4, cols=16),
    ),
    (
        "gemmini.preload",
        [ScratchpadAddrType(), AccumulatorAddrType()],
        PreloadOp,
    ),
    (
        "gemmini.compute_preloaded",
        [ScratchpadAddrType(), ScratchpadAddrType()],
        ComputePreloadedOp,
    ),
    (
        "gemmini.compute_accumulated",
        [ScratchpadAddrType(), ScratchpadAddrType()],
        ComputeAccumulatedOp,
    ),
    ("gemmini.fence", [], FenceOp),
    ("gemmini.flush", [], lambda: FlushOp(skip=3)),
]

ALL_CASES = RVV_CASES + GEMMINI_CASES


# =============================================================================
# Round-trip Tests
# =============================================================================


class TestPerOperationRoundTrip:
    """Every registered operation must survive print → parse → print."""

    @pytest.mark.parametrize(
        ("op_name", "arg_types", "build"),
        RVV_CASES,
        ids=[case[0] for case in RVV_CASES],
    )
    def test_rvv_op_roundtrips(
        self,
        op_name: str,
        arg_types: list[Attribute],
        build: Callable[..., Operation],
    ) -> None:
        printed = assert_roundtrips("rvv_op", arg_types, build)
        assert op_name in printed

    @pytest.mark.parametrize(
        ("op_name", "arg_types", "build"),
        GEMMINI_CASES,
        ids=[case[0] for case in GEMMINI_CASES],
    )
    def test_gemmini_op_roundtrips(
        self,
        op_name: str,
        arg_types: list[Attribute],
        build: Callable[..., Operation],
    ) -> None:
        printed = assert_roundtrips("gemmini_op", arg_types, build)
        assert op_name in printed


class TestRoundTripCoverage:
    """The round-trip suite must not fall behind the dialects."""

    def test_every_registered_op_is_covered(self) -> None:
        """
        Adding an op to either dialect without a round-trip case fails here.

        Without this check the suite would quietly cover fewer and fewer ops
        as the dialects grow, which is exactly how the memref defect survived.
        """
        registered = {op.name for op in RVV.operations} | {
            op.name for op in Gemmini.operations
        }
        covered = {case[0] for case in ALL_CASES}

        assert registered - covered == set(), (
            f"operations with no round-trip case: {sorted(registered - covered)}"
        )
        assert covered - registered == set(), (
            f"round-trip cases for unregistered ops: {sorted(covered - registered)}"
        )


class TestDynamicMemRefEncoding:
    """
    Regression tests pinning the dynamic-dimension encoding.

    These are the direct guard for the defect described in the module
    docstring. They assert on printed text rather than on object identity,
    because the bug was invisible at the object level.
    """

    def test_dynamic_memref_prints_as_question_mark(self) -> None:
        """`DYNAMIC_INDEX` prints as `?`, which is what MLIR expects."""
        printed = assert_roundtrips(
            "load", [dyn_memref(f32), IndexType()], Vle32F32M1Op
        )
        assert "memref<?xf32>" in printed
        assert "-1x" not in printed

    def test_dynamic_index_is_int64_min(self) -> None:
        """
        MLIR encodes a dynamic dimension as INT64_MIN, not -1.

        Pinned explicitly so that anyone tempted to write `[-1]` sees why the
        sentinel is what it is.
        """
        assert DYNAMIC_INDEX == -(2**63)

    def test_minus_one_shape_is_not_parseable(self) -> None:
        """
        Demonstrates the original defect: a `-1` extent prints unparseably.

        `MemRefType(f32, [-1])` is accepted at construction and passes
        `verify()`, so nothing short of a parse catches it. This test asserts
        the failure mode directly, so the guard above cannot be weakened
        without a test turning red.
        """
        module = wrap_in_function(
            "bad_load",
            [MemRefType(f32, [-1]), IndexType()],
            Vle32F32M1Op,
        )
        module.verify()  # the defect is invisible to verification

        printed = print_module(module)
        assert "memref<-1xf32>" in printed

        with pytest.raises(ParseError, match=r"[Ss]hape"):
            Parser(make_context(), printed).parse_module()


class TestPipelineRoundTrip:
    """
    Multi-operation kernels must round-trip, not just isolated ops.

    Isolated ops can round-trip while a realistic kernel does not, because
    chained SSA values, result types and properties interact.
    """

    def test_fp32_gemm_kernel_roundtrips(self) -> None:
        """The FP32 micro-kernel inner-loop body round-trips."""
        arg_types: list[Attribute] = [
            IndexType(),
            dyn_memref(f32),
            f32,
            dyn_memref(f32),
            f32,
        ]
        block = Block(arg_types=arg_types)
        avl, base_a, scalar_b, base_c, zero = block.args

        vsetvli = VsetvliOp(avl, sew="e32", lmul="m1")
        block.add_op(vsetvli)
        load_a = Vle32F32M1Op(base_a, vsetvli.vl)
        block.add_op(load_a)
        acc = VfmvVfF32M1Op(zero, vsetvli.vl)
        block.add_op(acc)
        fma = VfmaccVfF32M1Op(acc.result, scalar_b, load_a.result, vsetvli.vl)
        block.add_op(fma)
        relu = VfmaxVfF32M1Op(fma.result, zero, vsetvli.vl)
        block.add_op(relu)
        block.add_op(Vse32F32M1Op(base_c, relu.result, vsetvli.vl))
        block.add_op(ReturnOp())

        module = ModuleOp(
            [FuncOp.from_region("gemm_f32", arg_types, [], Region([block]))]
        )
        module.verify()

        printed = print_module(module)
        reparsed = Parser(make_context(), printed).parse_module()
        reparsed.verify()
        assert print_module(reparsed) == printed

    def test_quantized_int8_pipeline_roundtrips(self) -> None:
        """The full INT8 quantized pipeline round-trips end to end."""
        arg_types: list[Attribute] = [
            IndexType(),
            dyn_memref(i8),
            i8,
            dyn_memref(i8),
            i16,
            IndexType(),
        ]
        block = Block(arg_types=arg_types)
        avl, base_act, weight, base_out, zero_i16, shift = block.args

        vsetvli = VsetvliOp(avl, sew="e8", lmul="m1")
        block.add_op(vsetvli)
        vl = vsetvli.vl
        load_act = Vle8I8M1Op(base_act, vl)
        block.add_op(load_act)
        acc = VmvVxI16M2Op(zero_i16, vl)
        block.add_op(acc)
        mac = VwmaccVxI16M2Op(acc.result, weight, load_act.result, vl)
        block.add_op(mac)
        requant = VnclipWxI8M1Op(mac.result, shift, vl)
        block.add_op(requant)
        block.add_op(Vse8I8M1Op(base_out, requant.result, vl))
        block.add_op(ReturnOp())

        module = ModuleOp(
            [FuncOp.from_region("gemm_i8", arg_types, [], Region([block]))]
        )
        module.verify()

        printed = print_module(module)
        reparsed = Parser(make_context(), printed).parse_module()
        reparsed.verify()
        assert print_module(reparsed) == printed

    def test_gemmini_single_tile_gemm_roundtrips(self) -> None:
        """A complete Gemmini single-tile GEMM sequence round-trips."""
        arg_types: list[Attribute] = [
            DramAddrType(),
            DramAddrType(),
            DramAddrType(),
            ScratchpadAddrType(),
            ScratchpadAddrType(),
            AccumulatorAddrType(),
            IndexType(),
            IndexType(),
            ScratchpadAddrType(),
        ]
        block = Block(arg_types=arg_types)
        (
            dram_a,
            dram_b,
            dram_c,
            sp_a,
            sp_b,
            acc_c,
            ld_stride,
            st_stride,
            garbage,
        ) = block.args

        block.add_op(FlushOp(skip=0))
        block.add_op(ConfigExOp(dataflow="WS", activation="relu"))
        block.add_op(ConfigLdOp(ld_stride))
        block.add_op(MvinOp(dram_a, sp_a, rows=16, cols=16))
        block.add_op(MvinOp(dram_b, sp_b, rows=16, cols=16))
        block.add_op(PreloadOp(sp_b, acc_c))
        block.add_op(ComputePreloadedOp(sp_a, garbage))
        block.add_op(ConfigStOp(st_stride))
        block.add_op(MvoutOp(dram_c, acc_c, rows=16, cols=16))
        block.add_op(FenceOp())
        block.add_op(ReturnOp())

        module = ModuleOp(
            [FuncOp.from_region("gemmini_gemm", arg_types, [], Region([block]))]
        )
        module.verify()

        printed = print_module(module)
        reparsed = Parser(make_context(), printed).parse_module()
        reparsed.verify()
        assert print_module(reparsed) == printed


class TestDialectIsolation:
    """The parser must actually consult our dialects."""

    def test_unregistered_rvv_op_is_rejected(self) -> None:
        """
        A made-up op in the `rvv` namespace must fail to parse.

        This validates the test harness itself: if the context permitted
        unregistered operations, every round-trip test above would pass
        vacuously without the dialect definitions being exercised.
        """
        bogus = (
            "builtin.module {\n"
            '  "rvv.definitely_not_an_op"() : () -> ()\n'
            "}\n"
        )
        with pytest.raises(ParseError, match="definitely_not_an_op"):
            Parser(make_context(), bogus).parse_module()
