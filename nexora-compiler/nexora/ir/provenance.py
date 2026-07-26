"""
Provenance — traceability from IR construction to emitted C.

Every operation the Nexora compiler creates is tagged, at the moment of
creation, with a stable identity and a semantic role. Those tags are what the
traceability matrix is built from:

    model op  ->  MLIR op  ->  C line  ->  RVV intrinsic

DO-178C Level A requires exactly this source-to-object mapping, and producing
it by hand is the most tedious artefact a certification applicant faces.
Emitting it mechanically is a deliberate product feature, not a debugging aid.

Three properties are load-bearing, and each has tests:

    Completeness  every generated op carries an identity; an untagged op is a
                  hole in the matrix
    Uniqueness    no two ops share an ID, or the matrix maps one identifier to
                  two places
    Determinism   the same kernel specification yields byte-identical IDs on
                  every run, so a dossier can be regenerated and audited

Why attributes rather than locations
------------------------------------
MLIR's C++ API attaches a `Location` to every operation. xDSL does not model
locations at all — `Operation` has no `.location`. Provenance therefore rides
on **discardable attributes** (`nexora.id`, `nexora.role`), which do survive
print/parse and so can be written to disk as evidence.

Attributes come with one sharp edge: MLIR's own conversion passes discard them.
This was verified directly — a `nexora.loop_id` on an `scf.for` did not survive
`--convert-scf-to-emitc`, and that operation was converted rather than
dead-coded. Consequently the Nexora pipeline performs its own lowering and C
emission rather than routing traced IR through `mlir-opt`. Anything added here
must respect that: provenance is propagated by our passes, never reconstructed.
"""

from __future__ import annotations

from collections import Counter
from enum import Enum

from xdsl.dialects.builtin import StringAttr
from xdsl.ir import Block, Operation, Region

# =============================================================================
# Attribute keys
# =============================================================================
#
# The `nexora.` prefix marks these as ours. MLIR treats dotted attribute names
# as dialect-namespaced and leaves unrecognised ones alone when it can, which
# is what lets them round-trip through a printer and parser untouched.

NEXORA_ID = "nexora.id"
"""Stable, unique identifier for one operation."""

NEXORA_ROLE = "nexora.role"
"""What the operation *is* within the kernel, semantically."""

NEXORA_KERNEL = "nexora.kernel"
"""Kernel name, attached to the enclosing `func.func`."""

NEXORA_TRIP_FORMULA = "nexora.trip_formula"
"""Symbolic trip count of a loop, consumed by the Phase 5 WCET engine."""


class Role(str, Enum):
    """
    Semantic role of an operation within a generated kernel.

    Inherits from `str` so a role compares and serialises as its own value,
    letting callers pass either `Role.FMA` or `"fma"`.

    The vocabulary is intentionally open: `ProvenanceAllocator.tag` accepts any
    string. These are the roles Phase 3 emits, not a closed universe — later
    phases add their own without needing to change this enum.
    """

    # Vector configuration
    VSETVL = "vsetvl"

    # Accumulator lifecycle
    ACC_INIT = "acc_init"

    # Data movement
    LOAD_A = "load_a"
    LOAD_B_SCALAR = "load_b_scalar"
    STORE_C = "store_c"

    # Arithmetic
    FMA = "fma"

    # Loop structure — the Phase 5 WCET engine keys off these
    LOOP_M = "loop_m"
    LOOP_K = "loop_k"

    # Scalar support code
    INDEX_CALC = "index_calc"
    CONSTANT = "constant"

    def __str__(self) -> str:
        return self.value


# =============================================================================
# Allocation
# =============================================================================


class ProvenanceAllocator:
    """
    Hands out deterministic, unique provenance IDs for one kernel.

    IDs take the form `{kernel_name}.op{NNNN}`, numbered from zero in creation
    order. Determinism comes from that ordering alone: no timestamps, no
    hashes, no object addresses. Generating the same kernel specification twice
    produces identical IDs, which is what makes a certification dossier
    reproducible.

    Fixed-width numbering means IDs sort lexicographically in numeric order —
    worth the four characters, because traceability matrices get read by people
    and diffed by tools.

    Example:
        alloc = ProvenanceAllocator("gemm_f32_m1n4")
        alloc.tag(load_op, Role.LOAD_A)     # gemm_f32_m1n4.op0000
        alloc.tag(fma_op, Role.FMA)         # gemm_f32_m1n4.op0001
    """

    __slots__ = ("_counter", "_kernel_name")

    def __init__(self, kernel_name: str) -> None:
        if not kernel_name:
            raise ValueError(
                "a kernel name is required; without it IDs would be "
                "ambiguous (e.g. '.op0000') and could collide across kernels"
            )
        self._kernel_name = kernel_name
        self._counter = 0

    @property
    def kernel_name(self) -> str:
        return self._kernel_name

    @property
    def count(self) -> int:
        """How many IDs have been handed out."""
        return self._counter

    def next_id(self) -> str:
        """Allocate the next identifier in sequence."""
        identifier = f"{self._kernel_name}.op{self._counter:04d}"
        self._counter += 1
        return identifier

    def tag(self, op: Operation, role: Role | str) -> Operation:
        """
        Attach provenance to `op` and return it.

        Returning the operation lets tagging wrap construction inline:

            block.add_op(alloc.tag(Vle32F32M1Op(base, vl), Role.LOAD_A))

        Re-tagging is rejected. Overwriting an existing ID would orphan it and
        silently punch a hole in the traceability matrix — precisely the class
        of defect this infrastructure exists to prevent.
        """
        if NEXORA_ID in op.attributes:
            existing = get_id(op)
            raise ValueError(
                f"operation is already tagged with id {existing!r}; "
                f"re-tagging would orphan that id and break traceability"
            )

        op.attributes[NEXORA_ID] = StringAttr(self.next_id())
        op.attributes[NEXORA_ROLE] = StringAttr(str(role))
        return op


# =============================================================================
# Accessors
# =============================================================================


def get_id(op: Operation) -> str | None:
    """The operation's provenance ID, or None if untagged."""
    attr = op.attributes.get(NEXORA_ID)
    return attr.data if isinstance(attr, StringAttr) else None


def get_role(op: Operation) -> str | None:
    """The operation's semantic role, or None if untagged."""
    attr = op.attributes.get(NEXORA_ROLE)
    return attr.data if isinstance(attr, StringAttr) else None


def is_traced(op: Operation) -> bool:
    """Whether the operation carries provenance."""
    return get_id(op) is not None


def set_trip_formula(op: Operation, formula: str) -> Operation:
    """
    Record a loop's symbolic trip count for the Phase 5 WCET engine.

    Stored as text rather than a parsed expression because Phase 3's job is to
    *record* the loop structure, not to analyse it. The WCET engine owns
    interpretation; keeping the boundary there stops timing analysis from
    leaking into the generator.
    """
    op.attributes[NEXORA_TRIP_FORMULA] = StringAttr(formula)
    return op


def get_trip_formula(op: Operation) -> str | None:
    """The loop's recorded symbolic trip count, or None."""
    attr = op.attributes.get(NEXORA_TRIP_FORMULA)
    return attr.data if isinstance(attr, StringAttr) else None


# =============================================================================
# Auditing
# =============================================================================


def _walk(scope: Operation | Block | Region):
    """Yield every operation in `scope`, including nested regions."""
    if isinstance(scope, Operation):
        yield scope
        for region in scope.regions:
            yield from _walk(region)
    elif isinstance(scope, Region):
        for block in scope.blocks:
            yield from _walk(block)
    else:
        for op in scope.ops:
            yield from _walk(op)


def untraced_ops(scope: Operation | Block | Region) -> list[Operation]:
    """
    Every operation in `scope` that carries no provenance.

    A non-empty result means the traceability matrix has holes. Generators
    should assert this is empty before emitting an evidence bundle.
    """
    return [op for op in _walk(scope) if not is_traced(op)]


def duplicate_ids(scope: Operation | Block | Region) -> list[str]:
    """
    Provenance IDs appearing on more than one operation, sorted.

    The allocator cannot produce a collision on its own, but a rewrite that
    clones an operation wholesale can — which is exactly what this guards
    against, since a duplicated ID maps one matrix entry to two places.
    """
    counts = Counter(
        identifier for op in _walk(scope) if (identifier := get_id(op)) is not None
    )
    return sorted(name for name, n in counts.items() if n > 1)
