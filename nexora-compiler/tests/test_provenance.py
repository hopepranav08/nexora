"""
Tests for the provenance infrastructure.

Provenance is the substrate of the traceability matrix, which
`implementation_plan.md` §3.4 identifies as a DO-178C Level A requirement and
the single most tedious artefact a certification applicant must produce by
hand. Three properties matter, and each is tested here:

  Completeness — every generated operation carries an identity. An untagged op
    is a hole in the traceability matrix.
  Uniqueness — two operations must never share an ID, or the matrix maps one
    identifier to two places and is worthless as evidence.
  Determinism — the same kernel specification must produce byte-identical IDs
    on every run. A certification dossier that cannot be reproduced cannot be
    audited.

xDSL has no `Location` support (`Operation` has no `.location`), so provenance
rides on discardable attributes. Those survive print/parse, which is what makes
them usable as an evidence carrier — but note they do *not* survive MLIR's
conversion passes, which is why the pipeline owns its own lowering. See the
Phase 3 design spec.
"""

from __future__ import annotations

from collections.abc import Callable

import pytest
from xdsl.dialects.builtin import IndexType, ModuleOp, StringAttr
from xdsl.dialects.func import FuncOp, ReturnOp
from xdsl.ir import Block, Region

from nexora.dialects.rvv import VsetvliOp
from nexora.ir.provenance import (
    NEXORA_ID,
    NEXORA_ROLE,
    ProvenanceAllocator,
    Role,
    duplicate_ids,
    get_id,
    get_role,
    get_trip_formula,
    is_traced,
    set_trip_formula,
    untraced_ops,
)


def make_op() -> VsetvliOp:
    """A minimal, valid operation to tag."""
    block = Block(arg_types=[IndexType()])
    op = VsetvliOp(block.args[0])
    block.add_op(op)
    return op


def _module_with(populate: Callable[[Block], None]) -> ModuleOp:
    """
    Build `module { func @k(index) { <populate>; return } }`.

    This is the nesting a real kernel has — operations live inside a function
    body, at least two regions deep — so auditing must descend to reach them.
    """
    block = Block(arg_types=[IndexType()])
    populate(block)
    block.add_op(ReturnOp())
    return ModuleOp(
        [FuncOp.from_region("k", [IndexType()], [], Region([block]))]
    )


def _two_ops(block: Block, alloc: ProvenanceAllocator) -> None:
    """One tagged operation and one deliberately left untagged."""
    tagged = VsetvliOp(block.args[0])
    untagged = VsetvliOp(block.args[0])
    block.add_op(tagged)
    block.add_op(untagged)
    alloc.tag(tagged, Role.VSETVL)


def _two_colliding_ops(block: Block) -> None:
    """Two operations forced to share an ID, as a buggy rewrite might."""
    for _ in range(2):
        op = VsetvliOp(block.args[0])
        block.add_op(op)
        op.attributes[NEXORA_ID] = StringAttr("k.op0000")


# =============================================================================
# Allocator
# =============================================================================


class TestProvenanceAllocator:
    """Tests for deterministic ID allocation."""

    def test_ids_are_sequential(self) -> None:
        alloc = ProvenanceAllocator("gemm_f32_m1n4")
        assert alloc.next_id() == "gemm_f32_m1n4.op0000"
        assert alloc.next_id() == "gemm_f32_m1n4.op0001"
        assert alloc.next_id() == "gemm_f32_m1n4.op0002"

    def test_ids_are_zero_padded(self) -> None:
        """
        Fixed-width IDs sort lexicographically in numeric order.

        A traceability matrix is read by humans and diffed by tools; `op0010`
        sorting before `op0009` would be a persistent annoyance in both.
        """
        alloc = ProvenanceAllocator("k")
        ids = [alloc.next_id() for _ in range(11)]
        assert ids[9] == "k.op0009"
        assert ids[10] == "k.op0010"
        assert sorted(ids) == ids

    def test_determinism_across_instances(self) -> None:
        """
        Two allocators with the same kernel name produce identical sequences.

        This is what makes a certification dossier reproducible: regenerating
        from the same specification must yield the same identifiers.
        """
        a = [ProvenanceAllocator("k").next_id() for _ in range(3)]
        b = [ProvenanceAllocator("k").next_id() for _ in range(3)]
        assert a == b

    def test_distinct_kernels_do_not_collide(self) -> None:
        """IDs are namespaced by kernel, so two kernels cannot clash."""
        assert (
            ProvenanceAllocator("gemm_a").next_id()
            != ProvenanceAllocator("gemm_b").next_id()
        )

    def test_kernel_name_is_required(self) -> None:
        """An empty kernel name would produce ambiguous IDs like '.op0000'."""
        with pytest.raises(ValueError, match="kernel name"):
            ProvenanceAllocator("")

    def test_count_reports_allocations(self) -> None:
        alloc = ProvenanceAllocator("k")
        assert alloc.count == 0
        alloc.next_id()
        alloc.next_id()
        assert alloc.count == 2

    def test_kernel_name_is_exposed(self) -> None:
        """The emitter reads this back to name the generated C function."""
        assert ProvenanceAllocator("gemm_f32_m1n4").kernel_name == "gemm_f32_m1n4"


# =============================================================================
# Tagging
# =============================================================================


class TestTagging:
    """Tests for attaching provenance to operations."""

    def test_tag_attaches_both_attributes(self) -> None:
        alloc = ProvenanceAllocator("k")
        op = alloc.tag(make_op(), Role.VSETVL)

        assert op.attributes[NEXORA_ID] == StringAttr("k.op0000")
        assert op.attributes[NEXORA_ROLE] == StringAttr("vsetvl")

    def test_tag_returns_the_operation(self) -> None:
        """Returning the op lets tagging wrap construction inline."""
        alloc = ProvenanceAllocator("k")
        op = make_op()
        assert alloc.tag(op, Role.FMA) is op

    def test_accessors_round_trip(self) -> None:
        alloc = ProvenanceAllocator("k")
        op = alloc.tag(make_op(), Role.LOAD_A)

        assert get_id(op) == "k.op0000"
        assert get_role(op) == "load_a"
        assert is_traced(op)

    def test_accessors_return_none_when_untagged(self) -> None:
        op = make_op()
        assert get_id(op) is None
        assert get_role(op) is None
        assert not is_traced(op)

    def test_role_accepts_a_plain_string(self) -> None:
        """
        Roles are open-ended by design.

        The enum names the roles this phase emits, but later phases will add
        their own; rejecting unknown strings would force a dialect change for
        every new kernel shape.
        """
        alloc = ProvenanceAllocator("k")
        op = alloc.tag(make_op(), "custom_future_role")
        assert get_role(op) == "custom_future_role"

    def test_tagging_twice_is_rejected(self) -> None:
        """
        Re-tagging would orphan the first ID, silently punching a hole in the
        traceability matrix. Fail loudly instead.
        """
        alloc = ProvenanceAllocator("k")
        op = alloc.tag(make_op(), Role.FMA)

        with pytest.raises(ValueError, match="already tagged"):
            alloc.tag(op, Role.STORE_C)

    def test_tagged_operation_still_verifies(self) -> None:
        """Provenance must not disturb the operation's own validity."""
        alloc = ProvenanceAllocator("k")
        op = alloc.tag(make_op(), Role.VSETVL)
        op.verify()


# =============================================================================
# Auditing a module
# =============================================================================


class TestAuditing:
    """Tests for the completeness and uniqueness checks."""

    def test_untraced_ops_finds_untagged(self) -> None:
        alloc = ProvenanceAllocator("k")
        block = Block(arg_types=[IndexType()])
        tagged = VsetvliOp(block.args[0])
        untagged = VsetvliOp(block.args[0])
        block.add_op(tagged)
        block.add_op(untagged)
        alloc.tag(tagged, Role.VSETVL)

        missing = untraced_ops(block)
        assert missing == [untagged]

    def test_untraced_ops_empty_when_complete(self) -> None:
        alloc = ProvenanceAllocator("k")
        block = Block(arg_types=[IndexType()])
        op = VsetvliOp(block.args[0])
        block.add_op(op)
        alloc.tag(op, Role.VSETVL)

        assert untraced_ops(block) == []

    def test_duplicate_ids_detects_collision(self) -> None:
        """
        A collision makes the matrix map one identifier to two operations.

        The allocator cannot produce this, but a buggy rewrite that copies an
        op wholesale can — which is exactly the failure this guards.
        """
        block = Block(arg_types=[IndexType()])
        first = VsetvliOp(block.args[0])
        second = VsetvliOp(block.args[0])
        block.add_op(first)
        block.add_op(second)
        for op in (first, second):
            op.attributes[NEXORA_ID] = StringAttr("k.op0000")
            op.attributes[NEXORA_ROLE] = StringAttr("vsetvl")

        assert duplicate_ids(block) == ["k.op0000"]

    def test_duplicate_ids_empty_when_unique(self) -> None:
        alloc = ProvenanceAllocator("k")
        block = Block(arg_types=[IndexType()])
        for _ in range(3):
            op = VsetvliOp(block.args[0])
            block.add_op(op)
            alloc.tag(op, Role.VSETVL)

        assert duplicate_ids(block) == []


    def test_auditing_descends_into_nested_regions(self) -> None:
        """
        The walk must reach operations inside regions, not just top-level ones.

        Real kernels are `func.func` containing `scf.while` containing
        `scf.for` containing the RVV ops — every operation that matters is
        nested at least three levels down. A walk that only saw the top level
        would report a fully-traced module while checking almost nothing.
        """
        alloc = ProvenanceAllocator("k")
        module = _module_with(lambda block: _two_ops(block, alloc))

        missing = untraced_ops(module)
        missing_roles = {get_role(op) for op in missing}

        # The nested untagged VsetvliOp is found; the tagged one is not.
        assert None in missing_roles
        assert not any(get_id(op) == "k.op0000" for op in missing)

    def test_duplicate_ids_detected_across_nesting(self) -> None:
        """A collision between two nested operations is still found."""
        module = _module_with(_two_colliding_ops)
        assert duplicate_ids(module) == ["k.op0000"]


# =============================================================================
# Trip formulae
# =============================================================================


class TestTripFormula:
    """
    Tests for the symbolic trip count recorded on loops.

    Phase 3 records this; the Phase 5 WCET engine interprets it. Keeping the
    boundary there stops timing analysis from leaking into the generator.
    """

    def test_round_trip(self) -> None:
        op = make_op()
        set_trip_formula(op, "ceil(m / vlmax)")
        assert get_trip_formula(op) == "ceil(m / vlmax)"

    def test_absent_by_default(self) -> None:
        """Only loops carry a trip formula; ordinary operations do not."""
        assert get_trip_formula(make_op()) is None

    def test_returns_the_operation(self) -> None:
        op = make_op()
        assert set_trip_formula(op, "k") is op

    def test_is_independent_of_tagging(self) -> None:
        """A trip formula can be attached before or after the id/role pair."""
        alloc = ProvenanceAllocator("k")
        op = make_op()
        set_trip_formula(op, "ceil(m / vlmax)")
        alloc.tag(op, Role.LOOP_M)

        assert get_trip_formula(op) == "ceil(m / vlmax)"
        assert get_role(op) == "loop_m"


# =============================================================================
# Role vocabulary
# =============================================================================


class TestRole:
    """Tests for the role vocabulary."""

    def test_roles_are_strings(self) -> None:
        """Roles compare equal to their string form, so callers may use either."""
        assert Role.FMA == "fma"
        assert str(Role.FMA) == "fma"

    def test_phase3_roles_present(self) -> None:
        """Every role the Phase 3 kernel shape emits is named."""
        expected = {
            "vsetvl",
            "acc_init",
            "load_a",
            "load_b_scalar",
            "fma",
            "store_c",
            "loop_m",
            "loop_k",
            "index_calc",
            "constant",
        }
        assert expected <= {r.value for r in Role}
