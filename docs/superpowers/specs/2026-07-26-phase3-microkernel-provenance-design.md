# Phase 3 Design — Micro-Kernel Generator with Provenance

**Date**: 2026-07-26
**Status**: Approved
**Context**: `implementation_plan.md` §5 Phase 3 · `ROADMAP.md` weeks 1–3

---

## 1. Goal

Generate parametric GEMM micro-kernels as xDSL IR, lower them to C with RVV
intrinsics, and carry **provenance** from IR construction through to a specific
line of emitted C.

The provenance is not a nicety. `implementation_plan.md` §3.4 makes it the
product: DO-178C Level A requires source-to-object traceability, and it is the
single most tedious artefact a certification applicant must produce. The plan
states the design constraint plainly — provenance is attached during lowering,
never reconstructed afterwards.

---

## 2. Findings That Constrain the Design

Established empirically before designing, not assumed:

| # | Finding | Consequence |
|:--|:---|:---|
| 1 | **xDSL has no `Location` support.** `Operation` has no `.location`; there is no `loc()` mechanism | Provenance must ride on discardable `attributes`, which do round-trip through print/parse |
| 2 | **MLIR conversion passes discard discardable attributes.** Verified: `nexora.loop_id` on an `scf.for` vanished under `--convert-scf-to-emitc`, and the op was converted, not dead-coded | We cannot route traced IR through MLIR conversion passes |
| 3 | **MLIR 20 provides `--convert-{scf,arith,memref,func}-to-emitc`** | Tempting free lowering, but ruled out by finding 2 for anything traced |
| 4 | **`mlir-translate --mlir-to-cpp` emits no location info** and renames all values to `v1, v2, v3` | It structurally cannot produce op→C-line mapping |

Findings 2 and 4 together mean the MLIR text pipeline cannot deliver the
project's central artefact. That is the whole basis of Decision D1.

---

## 3. Decisions

### D1 — We own the C emitter

Write `emit/c_emitter.py` in Python rather than using `mlir-translate`.

**Rationale.** Traceability to a C line is the product, and `mlir-translate`
cannot provide it (finding 4). Owning emission also:
- removes the WSL round-trip — the pipeline runs natively on Windows, which
  materially speeds the development loop
- gives us control over C readability, itself a certification selling point
- lets us handle the `vnclip` GCC/Clang signature divergence
  (`tracker.md`, toolchain finding 2) at the point of emission

**Cost.** ~600 lines. Acceptable because this is *not* a general C backend — it
prints the narrow, closed set of IR shapes our own generator produces.

**Mitigation.** `mlir-translate` is retained as a **differential test oracle**:
lower the same kernel both ways, compile both, assert identical numerics. A bug
in our emitter shows up as a numeric mismatch rather than silently shipping.

### D2 — Tile height is expressed in vector registers, not elements

The tile is `m_vregs × VLMAX(SEW, LMUL, VLEN)` elements tall, where `m_vregs`
is a compile-time constant.

**Rationale.** A fixed element count (e.g. "8 rows") wastes half the vector unit
on a 256-bit machine or overflows a 128-bit one. Expressing the tile in
registers makes one source scale across both boards.

This is also **why the WCET claim works**: `m_vregs` is compile-time, so

```
trips = ceil( m / (m_vregs × VLMAX) )
```

is symbolic, exact, and parametric in VLEN. The tiling decision and the timing
bound are the same fact viewed twice.

### D3 — Strip-mine loop is `scf.while` + provenance attributes, not a custom op

**Considered**: a custom `nexora.vla_for` op carrying its own trip-count
semantics. Rejected.

**Rationale.** A custom op would make WCET analysis marginally more direct, but
standard `scf` keeps the IR interoperable with MLIR tooling — which matters for
certification workflows that may expect standard MLIR. Since D1 means we no
longer route traced IR through MLIR conversion passes, finding 2 no longer
applies to us, so attributes *do* survive our own pipeline end to end.

`scf.for` cannot express the strip-mine loop because its `step` must be
loop-invariant, while ours is the runtime `vl`. `scf.while` supports it.

### D4 — Flat provenance attributes

Two discardable attributes per op:

- `nexora.id` — stable unique identifier, deterministic for a given `KernelSpec`
- `nexora.role` — semantic role (`vsetvl`, `acc_init`, `load_a`, `fma`,
  `store_c`, `loop_m`, `loop_k`, …)

**Rationale over a nested `DictionaryAttr`**: printed IR stays readable, which
matters when the IR is itself a certification artefact. Determinism matters
because a certification dossier must be reproducible — the same spec must
produce byte-identical IDs.

---

## 4. Generated Kernel Shape

Target C for `KernelSpec(m_vregs=1, nr=4, dtype="f32")`:

```c
void nexora_gemm_f32_m1n4(size_t m, size_t k,
                          const float *A, const float *B,
                          float *C, size_t ldc) {
    for (size_t i = 0; i < m; ) {                       /* strip-mine, VLA */
        size_t vl = __riscv_vsetvl_e32m1(m - i);
        vfloat32m1_t c0 = __riscv_vfmv_v_f_f32m1(0.0f, vl);
        vfloat32m1_t c1 = __riscv_vfmv_v_f_f32m1(0.0f, vl);
        vfloat32m1_t c2 = __riscv_vfmv_v_f_f32m1(0.0f, vl);
        vfloat32m1_t c3 = __riscv_vfmv_v_f_f32m1(0.0f, vl);
        for (size_t p = 0; p < k; ++p) {                /* reduction */
            vfloat32m1_t a = __riscv_vle32_v_f32m1(A + p * m + i, vl);
            c0 = __riscv_vfmacc_vf_f32m1(c0, B[p * 4 + 0], a, vl);
            c1 = __riscv_vfmacc_vf_f32m1(c1, B[p * 4 + 1], a, vl);
            c2 = __riscv_vfmacc_vf_f32m1(c2, B[p * 4 + 2], a, vl);
            c3 = __riscv_vfmacc_vf_f32m1(c3, B[p * 4 + 3], a, vl);
        }
        __riscv_vse32_v_f32m1(C + 0 * ldc + i, c0, vl);
        __riscv_vse32_v_f32m1(C + 1 * ldc + i, c1, vl);
        __riscv_vse32_v_f32m1(C + 2 * ldc + i, c2, vl);
        __riscv_vse32_v_f32m1(C + 3 * ldc + i, c3, vl);
        i += vl;
    }
}
```

### Data layout (pinned — the reference test depends on it)

The index expressions above are only meaningful against an explicit layout:

| Buffer | Logical shape | Element at | Note |
|:---|:---|:---|:---|
| `A` | `k × m` | `A[p * m + i]` | Panel-packed so the `m` dimension is contiguous, making the vector load unit-stride |
| `B` | `k × nr` | `B[p * nr + j]` | Row-major; each element is broadcast as the `vfmacc` scalar |
| `C` | `nr × ldc` | `C[j * ldc + i]` | Row `j` holds accumulator `j`; `ldc ≥ m` |

Computed: `C[j][i] += Σ_p A[p][i] · B[p][j]`.

`A` being `k × m` rather than `m × k` is deliberate: it makes the innermost
vector load contiguous, which is the entire point of packing in a BLIS-style
kernel. The NumPy reference must transpose accordingly.

Two nested loops, and the WCET structure falls straight out:

```
WCET = C_pro + ceil(m / VLMAX) × ( C_outer + k × C_inner ) + C_epi
```

`C_inner` is a branch-free straight-line block of `nr + 1` known intrinsics.
Both trip counts are known symbolically. This is the Phase 5 formula, already
visible in the Phase 3 output — which is why provenance and loop structure must
be recorded now.

### IR structure

- `func.func` — carries `nexora.kernel` (survives even MLIR passes, per finding 2)
- `scf.while` — the strip-mine loop; `nexora.role = "loop_m"`,
  plus `nexora.trip_formula`
- `scf.for` with `nr` `iter_args` — the k reduction; accumulators are
  loop-carried SSA values, `nexora.role = "loop_k"`
- RVV dialect ops in the body, each tagged with `nexora.id` / `nexora.role`

---

## 5. Components

| Module | Responsibility | Depends on |
|:---|:---|:---|
| `nexora/ir/provenance.py` | Assign/read `nexora.id` + `nexora.role`; deterministic ID allocator; helpers to propagate through rewrites | xDSL builtin attrs |
| `nexora/generators/microkernel.py` | `KernelSpec` → traced xDSL module | provenance, rvv dialect |
| `nexora/transforms/rvv_to_emitc.py` | RVV ops → `emitc.call_opaque`, preserving provenance; resolves the GCC/Clang `vnclip` split | provenance, rvv, emitc |
| `nexora/emit/c_emitter.py` | Lowered IR → C text, recording line numbers while writing | — |
| `nexora/emit/line_map.py` | `nexora.id → C line` traceability artefact | — |

Each is independently testable. The generator can be tested without the
emitter; the emitter can be tested on hand-built IR.

---

## 6. Testing Strategy

Consistent with the existing gates (168 tests, 100% coverage, pyright strict,
ruff — all must stay green).

1. **IR validity** — generated module verifies; round-trips print→parse→print
   byte-identically, reusing the existing `test_ir_roundtrip.py` harness.
2. **Provenance completeness** — every generated op has both `nexora.id` and
   `nexora.role`; all IDs unique.
3. **Determinism** — generating twice from the same `KernelSpec` yields
   byte-identical IR including IDs. A certification dossier must be reproducible.
4. **Parametric coverage** — `nr ∈ {1, 2, 4, 8}` × `dtype ∈ {f32}` all generate
   and verify.
5. **Numerical correctness** (once the emitter lands) — generated C compiled and
   run under QEMU at VLEN 128 **and** 256, checked against a NumPy reference.
   Both VLENs are mandatory: `tracker.md` records that a missing strip-mine
   passes at 256 and silently corrupts at 128.
6. **Differential oracle** (once the emitter lands) — our emitter vs
   `mlir-translate`, numerics must agree.

---

## 7. Implementation Sequence

**This session** — items 1 and 2 only:

1. `ir/provenance.py` + tests
2. `generators/microkernel.py` (f32, `m_vregs=1`, parametric `nr`) + tests

**Next** — 3, then 4 and 5:

3. `transforms/rvv_to_emitc.py`
4. `emit/c_emitter.py` + `emit/line_map.py`
5. QEMU numerical validation at both VLENs; differential oracle

Stopping after item 2 leaves a complete, tested, reviewable slice rather than a
half-built pipeline.

---

## 8. Out of Scope

Deferred per `ROADMAP.md`, not forgotten:

- INT8 kernels — after f32 works end to end (the dialect already supports them)
- `m_vregs > 1` — the design admits it; the first implementation fixes it at 1
- The full BLIS 5-loop nest — we generate the micro-kernel plus its strip-mine
  loop, not the outer cache-blocking loops
- Model frontend, quantization, runtime, SDK, Gemmini
- The WCET engine itself — Phase 5. Phase 3 only records the structure it needs

---

## 9. Risks

| Risk | Mitigation |
|:---|:---|
| Our C emitter has a codegen bug | Differential oracle against `mlir-translate`; QEMU numerics vs NumPy at both VLENs |
| `scf.while` construction in xDSL proves awkward | Constructor verified to exist and accept before/after regions before this design was written |
| Provenance IDs collide or drift between runs | Determinism is an explicit test, not an assumption |
| Scope creep into Phase 5 | Phase 3 records loop structure; it does not analyse it |
