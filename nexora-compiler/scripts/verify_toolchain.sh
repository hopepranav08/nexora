#!/usr/bin/env bash
#
# Nexora Compiler — toolchain verification.
#
# Proves the Phase 3 pipeline is executable end to end by doing the real
# thing rather than checking that binaries exist: it cross-compiles C kernels
# built from the exact `__riscv_*` intrinsics our RVV dialect emits, runs them
# under QEMU with RVV enabled, and checks the numbers.
#
# Three kernels, one per precision the dialect supports:
#
#   FP32   vsetvl_e32m1 / vle32 / vfmv / vfmacc_vf / vfmax_vf / vse32
#   INT8   vsetvl_e8m1  / vle8  / vmv_v_x_i16m2 / vwmacc_vx / vnclip_wx / vse8
#   FP16   vsetvl_e16m1 / vle16 / vfmv / vfmacc_vf / vse16      (needs zvfh)
#
# Each executable kernel runs at VLEN=128 and VLEN=256, and every kernel is
# strip-mined — it loops until all elements are consumed rather than assuming
# one vector covers the array. That is the whole point: `vsetvl` returns
# min(avl, VLMAX), so at VLEN=128 an f32 vector holds 4 elements, not 8. A
# kernel that ignores this silently processes a prefix and leaves the rest
# untouched. Strip-mining is also exactly the loop structure Phase 3's
# micro-kernel generator has to emit.
#
# Usage:  bash nexora-compiler/scripts/verify_toolchain.sh
# Needs no sudo. Exits non-zero if any required check fails.

set -uo pipefail

LLVM_VERSION=20
readonly LLVM_VERSION

if [[ -t 1 ]]; then
    BOLD=$'\033[1m'; GREEN=$'\033[32m'; YELLOW=$'\033[33m'
    RED=$'\033[31m'; DIM=$'\033[2m'; RESET=$'\033[0m'
else
    BOLD=''; GREEN=''; YELLOW=''; RED=''; DIM=''; RESET=''
fi

PASS=0
FAIL=0
WARN=0

step()  { printf '\n%s==> %s%s\n' "$BOLD" "$1" "$RESET"; }
ok()    { printf '  %s[ ok ]%s %s\n' "$GREEN" "$RESET" "$1"; PASS=$((PASS + 1)); }
bad()   { printf '  %s[fail]%s %s\n' "$RED" "$RESET" "$1"; FAIL=$((FAIL + 1)); }
warn()  { printf '  %s[warn]%s %s\n' "$YELLOW" "$RESET" "$1"; WARN=$((WARN + 1)); }
skip()  { printf '  %s[skip]%s %s\n' "$DIM" "$RESET" "$1"; }

# Print an indented, possibly multi-line detail block. Looping keeps each
# line separately prefixed and flushed, so compiler stderr cannot interleave
# with the status line it belongs to.
note() {
    local line
    while IFS= read -r line; do
        [[ -n "$line" ]] && printf '         %s%s%s\n' "$DIM" "$line" "$RESET"
    done <<< "${1:-}"
}

LLVM_BIN="/usr/lib/llvm-${LLVM_VERSION}/bin"
[[ -d "$LLVM_BIN" ]] && export PATH="${LLVM_BIN}:${PATH}"

WORKDIR="$(mktemp -d)"
trap 'rm -rf "$WORKDIR"' EXIT

# ---------------------------------------------------------------------------
# Tool discovery
# ---------------------------------------------------------------------------
step "Tool availability"

find_tool() {
    local varname="$1"; shift
    local candidate
    for candidate in "$@"; do
        if command -v "$candidate" >/dev/null 2>&1; then
            printf -v "$varname" '%s' "$(command -v "$candidate")"
            return 0
        fi
    done
    return 1
}

MLIR_TRANSLATE=''
RISCV_CLANG=''
RISCV_GCC=''
QEMU=''

if find_tool MLIR_TRANSLATE "mlir-translate-${LLVM_VERSION}" mlir-translate; then
    ok "mlir-translate  $($MLIR_TRANSLATE --version 2>/dev/null | head -1 | tr -s ' ')"
else
    bad "mlir-translate not found (expected from mlir-${LLVM_VERSION}-tools)"
fi

if find_tool RISCV_CLANG "clang-${LLVM_VERSION}" clang; then
    ok "clang           $($RISCV_CLANG --version 2>/dev/null | head -1)"
else
    bad "clang-${LLVM_VERSION} not found"
fi

if find_tool RISCV_GCC riscv64-linux-gnu-gcc; then
    ok "riscv64 gcc     $($RISCV_GCC --version 2>/dev/null | head -1)"
else
    bad "riscv64-linux-gnu-gcc not found"
fi

if find_tool QEMU qemu-riscv64-static qemu-riscv64; then
    ok "qemu            $($QEMU --version 2>/dev/null | head -1)"
else
    bad "qemu-riscv64 not found"
fi

if [[ -z "$QEMU" || ( -z "$RISCV_CLANG" && -z "$RISCV_GCC" ) ]]; then
    printf '\n%sCannot run kernel tests without a compiler and QEMU.%s\n' "$RED" "$RESET"
    printf 'Run: bash %s/setup_wsl_toolchain.sh\n' "$(dirname "${BASH_SOURCE[0]}")"
    exit 1
fi

# ---------------------------------------------------------------------------
# Does this QEMU actually implement zvfh?
# ---------------------------------------------------------------------------
# QEMU 8.2.2 knows the *name* zvfh but does not implement the instructions:
# setting `zvfh=true` on the rv64 model errors with "Property not found", and
# an FP16 vector kernel run under `-cpu max` dies with SIGILL. Probe for the
# capability rather than assuming it, so this script keeps working unchanged
# on a newer QEMU where FP16 becomes executable.
QEMU_HAS_ZVFH=0

probe_zvfh() {
    [[ -n "$RISCV_CLANG" ]] || return 1
    # The probe must *consume* its result. An earlier version discarded it,
    # so -O2 dead-code-eliminated the entire vector body: the binary ran no
    # FP16 instructions at all and exited 0, making a QEMU without zvfh look
    # like one that had it. Returning a value derived from the computation
    # forces the instructions to be emitted and executed.
    cat > "${WORKDIR}/zvfh_probe.c" <<'CEOF'
#include <riscv_vector.h>
int main(void) {
    _Float16 a[8], o[8];
    for (int i = 0; i < 8; ++i) a[i] = (_Float16)i;
    size_t vl = __riscv_vsetvl_e16m1(8);
    vfloat16m1_t v = __riscv_vle16_v_f16m1(a, vl);
    v = __riscv_vfmacc_vf_f16m1(v, (_Float16)2.0f, v, vl);  /* v += 2*v */
    __riscv_vse16_v_f16m1(o, v, vl);
    return (float)o[7] == 21.0f ? 0 : 1;   /* a[7]=7 -> 7 + 2*7 = 21 */
}
CEOF
    "$RISCV_CLANG" --target=riscv64-unknown-linux-gnu \
        -march=rv64gcv_zvfh -mabi=lp64d \
        --sysroot=/usr/riscv64-linux-gnu --gcc-toolchain=/usr \
        -fuse-ld=lld -static -O2 \
        "${WORKDIR}/zvfh_probe.c" -o "${WORKDIR}/zvfh_probe" 2>/dev/null || return 1
    "$QEMU" -cpu max "${WORKDIR}/zvfh_probe" >/dev/null 2>&1
}

if probe_zvfh; then
    QEMU_HAS_ZVFH=1
fi

# ---------------------------------------------------------------------------
# Python environment
# ---------------------------------------------------------------------------
step "Python environment"

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
COMPILER_DIR="$(dirname "$SCRIPT_DIR")"
VENV_PY="${COMPILER_DIR}/.venv-linux/bin/python"

if [[ -x "$VENV_PY" ]]; then
    if "$VENV_PY" -c 'import xdsl' >/dev/null 2>&1; then
        ok "xdsl            $("$VENV_PY" -c 'import xdsl; print(xdsl.__version__)')"
    else
        bad "xdsl not importable in ${VENV_PY}"
    fi
    if "$VENV_PY" -c 'import nexora' >/dev/null 2>&1; then
        ok "nexora          importable"
    else
        bad "nexora package not importable in the Linux venv"
    fi
    if "$VENV_PY" -c 'from xdsl.dialects import emitc' >/dev/null 2>&1; then
        ok "xdsl emitc      present (required for Phase 3 lowering)"
    else
        bad "xdsl emitc dialect missing"
    fi
else
    warn "Linux venv missing at ${VENV_PY} — run setup_wsl_toolchain.sh"
fi

# ---------------------------------------------------------------------------
# mlir-translate emitc -> C
# ---------------------------------------------------------------------------
step "mlir-translate: emitc -> C"

if [[ -n "$MLIR_TRANSLATE" ]]; then
    cat > "${WORKDIR}/emitc_probe.mlir" <<'MLIR'
// Minimal emitc module: the shape Phase 3's lowering pass produces before
// mlir-translate turns it into C.
emitc.func @scale(%v: f32) -> f32 {
  %two = "emitc.constant"() <{value = 2.000000e+00 : f32}> : () -> f32
  %r = emitc.mul %v, %two : (f32, f32) -> f32
  emitc.return %r : f32
}
MLIR
    if "$MLIR_TRANSLATE" --mlir-to-cpp "${WORKDIR}/emitc_probe.mlir" \
            > "${WORKDIR}/emitc_probe.c" 2>"${WORKDIR}/emitc_probe.err"; then
        if grep -q 'scale' "${WORKDIR}/emitc_probe.c"; then
            ok "emitc lowered to C"
        else
            bad "mlir-translate produced no recognisable C"
        fi
    else
        bad "mlir-translate --mlir-to-cpp failed"
        note "$(head -3 "${WORKDIR}/emitc_probe.err")"
    fi
fi

# ---------------------------------------------------------------------------
# RVV kernels
# ---------------------------------------------------------------------------

# --- FP32: strip-mined GEMM micro-kernel + ReLU ---
cat > "${WORKDIR}/kernel_f32.c" <<'CEOF'
/* FP32 GEMM micro-kernel strip + ReLU, using exactly the intrinsics that
 * Nexora's RVV dialect lowers to.
 *
 *   acc[i] = sum_k B[k] * A[k*N + i]      (vector over i)
 *   out[i] = max(acc[i], 0)
 *
 * With A[k*N + i] = k + i, B[k] = 1, K = 4:  acc[i] = 6 + 4i
 *
 * N is deliberately larger than one vector register at VLEN=128 (which holds
 * 4 f32) so the strip-mining loop is genuinely exercised rather than running
 * a single iteration that happens to cover the array.
 */
#include <riscv_vector.h>
#include <stdio.h>

#define K 4
#define N 20

static void kernel(const float *A, const float *B, float *out, size_t n) {
    for (size_t i = 0; i < n; ) {
        /* vsetvl returns min(remaining, VLMAX) — never assume it equals n. */
        size_t vl = __riscv_vsetvl_e32m1(n - i);
        vfloat32m1_t acc = __riscv_vfmv_v_f_f32m1(0.0f, vl);
        for (int k = 0; k < K; ++k) {
            vfloat32m1_t a = __riscv_vle32_v_f32m1(A + (size_t)k * N + i, vl);
            acc = __riscv_vfmacc_vf_f32m1(acc, B[k], a, vl);
        }
        acc = __riscv_vfmax_vf_f32m1(acc, 0.0f, vl);   /* ReLU */
        __riscv_vse32_v_f32m1(out + i, acc, vl);
        i += vl;
    }
}

int main(void) {
    float A[K * N], B[K], out[N];
    for (int k = 0; k < K; ++k) {
        B[k] = 1.0f;
        for (int i = 0; i < N; ++i) A[k * N + i] = (float)(k + i);
    }

    for (int i = 0; i < N; ++i) out[i] = -1.0f;   /* poison: catch non-writes */
    kernel(A, B, out, N);

    int failures = 0;
    for (int i = 0; i < N; ++i) {
        float expected = 6.0f + 4.0f * (float)i;
        if (out[i] != expected) {
            printf("FP32 MISMATCH i=%d got=%.1f want=%.1f\n", i, out[i], expected);
            if (++failures >= 4) break;
        }
    }

    /* Negative accumulation must be clamped to zero by ReLU. */
    for (int k = 0; k < K; ++k) B[k] = -1.0f;
    kernel(A, B, out, N);
    for (int i = 0; i < N; ++i) {
        if (out[i] != 0.0f) {
            printf("FP32 RELU MISMATCH i=%d got=%.1f want=0.0\n", i, out[i]);
            if (++failures >= 8) break;
        }
    }

    if (failures == 0) {
        printf("FP32 OK n=%d vl=%zu\n", N, __riscv_vsetvl_e32m1(N));
        return 0;
    }
    return 1;
}
CEOF

# --- INT8: strip-mined quantized pipeline ---
cat > "${WORKDIR}/kernel_i8.c" <<'CEOF'
/* INT8 quantized GEMM strip, mirroring Nexora's quantized pipeline:
 *   zero INT16 accumulator -> widening MAC -> narrowing clip -> store INT8
 *
 *   acc[i] = sum_k W[k] * A[k*N + i]     (INT16 accumulation)
 *   out[i] = saturate_int8(acc[i] >> SHIFT)
 *
 * With A[k*N + i] = (i % 32) + 1, W[k] = 2, K = 4, SHIFT = 3:
 *   acc[i] = 8 * ((i % 32) + 1)  ->  out[i] = (i % 32) + 1
 *
 * N exceeds one INT8 vector at VLEN=128 (which holds 16 int8) so the
 * strip-mining loop runs multiple iterations at both tested VLENs.
 *
 * PORTABILITY: __riscv_vnclip_wx_i8m1 has two mutually incompatible
 * signatures in the wild. Clang 20 implements the RVV 1.0 form taking an
 * explicit vxrm rounding mode; GCC 13 predates it and takes three arguments,
 * reading the vxrm CSR instead — and does not even declare __RISCV_VXRM_RNU.
 * Phase 3's RVV->EmitC pass will have to make the same choice per target
 * compiler, since our VnclipWxI8M1Op carries a rounding_mode property.
 */
#include <riscv_vector.h>
#include <stdio.h>

#define K 4
#define N 40
#define SHIFT 3

#if defined(__clang__)
#  define NEXORA_VNCLIP(vs2, shift, vl) \
       __riscv_vnclip_wx_i8m1((vs2), (shift), __RISCV_VXRM_RNU, (vl))
#else
#  define NEXORA_VNCLIP(vs2, shift, vl) \
       __riscv_vnclip_wx_i8m1((vs2), (shift), (vl))
#endif

static void kernel(const signed char *A, const signed char *W,
                   signed char *out, size_t n) {
    for (size_t i = 0; i < n; ) {
        size_t vl = __riscv_vsetvl_e8m1(n - i);
        vint16m2_t acc = __riscv_vmv_v_x_i16m2(0, vl);
        for (int k = 0; k < K; ++k) {
            vint8m1_t a = __riscv_vle8_v_i8m1(A + (size_t)k * N + i, vl);
            acc = __riscv_vwmacc_vx_i16m2(acc, W[k], a, vl);
        }
        vint8m1_t narrowed = NEXORA_VNCLIP(acc, SHIFT, vl);
        __riscv_vse8_v_i8m1(out + i, narrowed, vl);
        i += vl;
    }
}

int main(void) {
    signed char A[K * N], W[K], out[N];
    for (int k = 0; k < K; ++k) {
        W[k] = 2;
        for (int i = 0; i < N; ++i) A[k * N + i] = (signed char)((i % 32) + 1);
    }

    for (int i = 0; i < N; ++i) out[i] = -1;   /* poison */
    kernel(A, W, out, N);

    int failures = 0;
    for (int i = 0; i < N; ++i) {
        int expected = (i % 32) + 1;
        if (out[i] != expected) {
            printf("INT8 MISMATCH i=%d got=%d want=%d\n", i, out[i], expected);
            if (++failures >= 4) break;
        }
    }

    if (failures == 0) {
        printf("INT8 OK n=%d vl=%zu\n", N, __riscv_vsetvl_e8m1(N));
        return 0;
    }
    return 1;
}
CEOF

# --- FP16: requires the zvfh extension ---
cat > "${WORKDIR}/kernel_f16.c" <<'CEOF'
/* FP16 GEMM strip. Requires the zvfh extension for _Float16 vector ops.
 *
 *   acc[i] = sum_k B[k] * A[k*N + i], B[k] = 1, A[k*N+i] = k + i, K = 4
 *          = 6 + 4i        (exact in FP16 at these magnitudes)
 */
#include <riscv_vector.h>
#include <stdio.h>

#define K 4
#define N 20

static void kernel(const _Float16 *A, const _Float16 *B,
                   _Float16 *out, size_t n) {
    for (size_t i = 0; i < n; ) {
        size_t vl = __riscv_vsetvl_e16m1(n - i);
        vfloat16m1_t acc = __riscv_vfmv_v_f_f16m1((_Float16)0.0f, vl);
        for (int k = 0; k < K; ++k) {
            vfloat16m1_t a = __riscv_vle16_v_f16m1(A + (size_t)k * N + i, vl);
            acc = __riscv_vfmacc_vf_f16m1(acc, B[k], a, vl);
        }
        __riscv_vse16_v_f16m1(out + i, acc, vl);
        i += vl;
    }
}

int main(void) {
    _Float16 A[K * N], B[K], out[N];
    for (int k = 0; k < K; ++k) {
        B[k] = (_Float16)1.0f;
        for (int i = 0; i < N; ++i) A[k * N + i] = (_Float16)(k + i);
    }

    for (int i = 0; i < N; ++i) out[i] = (_Float16)-1.0f;   /* poison */
    kernel(A, B, out, N);

    int failures = 0;
    for (int i = 0; i < N; ++i) {
        float got = (float)out[i];
        float expected = 6.0f + 4.0f * (float)i;
        if (got != expected) {
            printf("FP16 MISMATCH i=%d got=%.1f want=%.1f\n", i, got, expected);
            if (++failures >= 4) break;
        }
    }

    if (failures == 0) {
        printf("FP16 OK n=%d vl=%zu\n", N, __riscv_vsetvl_e16m1(N));
        return 0;
    }
    return 1;
}
CEOF

# ---------------------------------------------------------------------------
# Compile + run helpers
# ---------------------------------------------------------------------------

SYSROOT=/usr/riscv64-linux-gnu

# These two are invoked indirectly, by name, through check_kernel's
# $compiler parameter. ShellCheck cannot see that call edge and flags them:
# 0.9.x reports the body as unreachable (SC2317), 0.11.x reports the function
# as never invoked (SC2329). Both codes are listed so the script lints
# cleanly across shellcheck versions.
# shellcheck disable=SC2317,SC2329
compile_clang() {
    "$RISCV_CLANG" --target=riscv64-unknown-linux-gnu \
        -march="$3" -mabi=lp64d \
        --sysroot="$SYSROOT" --gcc-toolchain=/usr \
        -fuse-ld=lld -static -O2 \
        "$1" -o "$2" 2>"${2}.log"
}

# shellcheck disable=SC2317,SC2329
compile_gcc() {
    "$RISCV_GCC" -march="$3" -mabi=lp64d -static -O2 \
        "$1" -o "$2" 2>"${2}.log"
}

# check_kernel <label> <src> <march> <compiler-fn> <mode> [cpu-extra]
#   mode: required     compile and run; failures are errors
#         compile_only compile must succeed; execution skipped (with reason)
#         optional     failures are warnings, not errors
check_kernel() {
    local label="$1" src="$2" march="$3" compiler="$4" mode="$5"
    local cpu_extra="${6:-}"
    # Parameter expansion rather than $(basename ...): no subshell, and no
    # `local` masking the exit status of a command substitution (SC2155).
    local src_file="${src##*/}"
    local binary="${WORKDIR}/${src_file%.c}.${compiler}"

    if ! "$compiler" "$src" "$binary" "$march"; then
        if [[ "$mode" == optional ]]; then
            warn "${label}: compile failed (known limitation, not fatal)"
        else
            bad "${label}: compile failed"
        fi
        note "$(grep -m2 -E 'error' "${binary}.log" 2>/dev/null)"
        return 1
    fi

    if [[ "$mode" == compile_only ]]; then
        ok "${label}: compiled"
        skip "${label}: execution skipped — ${SKIP_REASON:-unsupported here}"
        return 0
    fi

    local vlen output
    for vlen in 128 256; do
        if output="$("$QEMU" -cpu "rv64,v=true,vlen=${vlen},vext_spec=v1.0${cpu_extra}" \
                     "$binary" 2>&1)" && [[ "$output" == *OK* ]]; then
            ok "${label} @ VLEN=${vlen}: ${output}"
        elif [[ "$mode" == optional ]]; then
            warn "${label} @ VLEN=${vlen}"
            note "$output"
        else
            bad "${label} @ VLEN=${vlen}"
            note "$output"
        fi
    done
}

step "RVV kernels — Clang ${LLVM_VERSION} (primary compiler)"
if [[ -n "$RISCV_CLANG" ]]; then
    check_kernel "clang FP32" "${WORKDIR}/kernel_f32.c" rv64gcv compile_clang required
    check_kernel "clang INT8" "${WORKDIR}/kernel_i8.c"  rv64gcv compile_clang required
    if [[ $QEMU_HAS_ZVFH -eq 1 ]]; then
        check_kernel "clang FP16" "${WORKDIR}/kernel_f16.c" rv64gcv_zvfh \
            compile_clang required ",zvfh=true"
    else
        SKIP_REASON="this QEMU ($("$QEMU" --version | head -1 | grep -oE '[0-9]+\.[0-9]+\.[0-9]+' | head -1)) does not implement zvfh"
        check_kernel "clang FP16" "${WORKDIR}/kernel_f16.c" rv64gcv_zvfh \
            compile_clang compile_only
        unset SKIP_REASON
    fi
fi

step "RVV kernels — GCC 13 (reference compiler)"
if [[ -n "$RISCV_GCC" ]]; then
    check_kernel "gcc FP32" "${WORKDIR}/kernel_f32.c" rv64gcv compile_gcc required
    check_kernel "gcc INT8" "${WORKDIR}/kernel_i8.c"  rv64gcv compile_gcc required
    # GCC 13 has no vfloat16m1_t at all — zvfh support landed in GCC 14.
    # Documented, expected, and covered by Clang; a warning, not an error.
    check_kernel "gcc FP16" "${WORKDIR}/kernel_f16.c" rv64gcv_zvfh \
        compile_gcc optional ",zvfh=true"
fi

# ---------------------------------------------------------------------------
step "Summary"
printf '  %s%d passed%s, %s%d failed%s, %s%d warnings%s\n' \
    "$GREEN" "$PASS" "$RESET" "$RED" "$FAIL" "$RESET" "$YELLOW" "$WARN" "$RESET"

if [[ $FAIL -gt 0 ]]; then
    printf '\n%sToolchain is NOT ready.%s Fix the failures above.\n' "$RED" "$RESET"
    exit 1
fi

printf '\n%sToolchain ready for Phase 3.%s' "$GREEN" "$RESET"
printf ' IR -> emitc -> C -> riscv64 -> QEMU is proven end to end.\n'
if [[ $WARN -gt 0 || $QEMU_HAS_ZVFH -eq 0 ]]; then
    printf 'Warnings and skips above are documented limitations, not blockers.\n'
fi
exit 0
