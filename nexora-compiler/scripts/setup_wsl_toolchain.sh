#!/usr/bin/env bash
#
# Nexora Compiler — WSL2 / Ubuntu 24.04 toolchain installer.
#
# Installs everything needed to take Nexora IR all the way to a running
# RISC-V binary:
#
#   xDSL + Python        generate and lower IR                (Phases 2-3)
#   mlir-translate       emitc dialect  -> portable C          (Phase 3)
#   RISC-V Clang/GCC     C + RVV intrinsics -> riscv64 binary  (Phase 3)
#   QEMU (RVV)           run and validate that binary          (Phase 3)
#
# Usage (from the repository root, inside WSL):
#     bash nexora-compiler/scripts/setup_wsl_toolchain.sh
#
# The script is idempotent — re-running it is safe and will only install
# what is missing. It requires sudo for apt operations and will prompt.
#
# WHY TWO C COMPILERS
# -------------------
# Ubuntu 24.04 ships only GCC 13.2 for riscv64; there is no GCC 14 in the
# archive. GCC 13 handles the FP32 and INT8 `__riscv_*` intrinsics our RVV
# dialect emits, but support for the `zvfh` extension — required by every
# FP16 op in the dialect — did not become solid until GCC 14. Clang 20
# implements the full RVV 1.0 intrinsic API including zvfh, so we install
# both and cross-compile Clang against the GCC sysroot. Clang is the default
# for FP16 work; GCC remains available as a second reference implementation,
# which is useful when a numerical discrepancy needs to be attributed to a
# compiler bug rather than to our codegen.

set -euo pipefail

# --- Pinned versions --------------------------------------------------------
# LLVM 20.1.2 is what noble-updates/universe carries. Pinning the major
# version keeps mlir-translate's emitc output stable; an unpinned upgrade
# could silently change the C we generate.
LLVM_VERSION=20

readonly LLVM_VERSION

# --- Output helpers ---------------------------------------------------------
if [[ -t 1 ]]; then
    BOLD=$'\033[1m'; GREEN=$'\033[32m'; YELLOW=$'\033[33m'
    RED=$'\033[31m'; RESET=$'\033[0m'
else
    BOLD=''; GREEN=''; YELLOW=''; RED=''; RESET=''
fi

step()  { printf '\n%s==> %s%s\n' "$BOLD" "$1" "$RESET"; }
ok()    { printf '  %s[ ok ]%s %s\n' "$GREEN" "$RESET" "$1"; }
warn()  { printf '  %s[warn]%s %s\n' "$YELLOW" "$RESET" "$1"; }
fail()  { printf '  %s[fail]%s %s\n' "$RED" "$RESET" "$1" >&2; }

# --- Preflight --------------------------------------------------------------
step "Preflight checks"

if [[ ! -r /etc/os-release ]]; then
    fail "cannot read /etc/os-release; this script targets Ubuntu."
    exit 1
fi
# shellcheck disable=SC1091
. /etc/os-release

if [[ "${ID:-}" != "ubuntu" ]]; then
    fail "expected Ubuntu, found '${ID:-unknown}'."
    exit 1
fi
ok "Ubuntu ${VERSION_ID:-unknown}"

if [[ "${VERSION_ID:-}" != "24.04" ]]; then
    warn "tested on Ubuntu 24.04; ${VERSION_ID:-unknown} may need different package names."
fi

if [[ $EUID -eq 0 ]]; then
    fail "do not run this as root — it creates a venv that should belong to you."
    exit 1
fi

step "Requesting sudo (needed for apt)"
sudo -v
ok "sudo authenticated"

# --- APT packages -----------------------------------------------------------
step "Installing system packages"

PACKAGES=(
    # Build basics
    build-essential
    cmake
    ninja-build
    pkg-config
    git
    curl

    # Python — xDSL and the Nexora package itself
    python3
    python3-venv
    python3-pip

    # MLIR: provides mlir-translate (emitc -> C) and mlir-opt
    "mlir-${LLVM_VERSION}-tools"

    # Clang toolchain: primary RISC-V C compiler (full RVV 1.0 + zvfh)
    "clang-${LLVM_VERSION}"
    "lld-${LLVM_VERSION}"

    # GCC RISC-V cross toolchain: provides the sysroot/libc that Clang
    # cross-compiles against, plus a second reference compiler
    gcc-riscv64-linux-gnu
    g++-riscv64-linux-gnu
    binutils-riscv64-linux-gnu
    libc6-dev-riscv64-cross

    # QEMU: user-mode emulation for running riscv64 binaries with RVV
    qemu-user-static
    qemu-system-misc
)

sudo apt-get update -qq
# --no-install-recommends keeps the WSL image lean; every package we
# actually depend on is listed explicitly above.
sudo DEBIAN_FRONTEND=noninteractive apt-get install -y --no-install-recommends \
    "${PACKAGES[@]}"
ok "system packages installed"

# --- PATH for LLVM tools ----------------------------------------------------
step "Exposing LLVM ${LLVM_VERSION} tools on PATH"

# Ubuntu installs versioned LLVM under /usr/lib/llvm-N/bin and does not
# always create unversioned symlinks. Rather than symlink into /usr/bin
# (which would collide with any other LLVM the user installs later), add
# the directory to PATH via a profile snippet.
LLVM_BIN="/usr/lib/llvm-${LLVM_VERSION}/bin"
PROFILE_SNIPPET="/etc/profile.d/nexora-llvm.sh"

if [[ -d "$LLVM_BIN" ]]; then
    sudo tee "$PROFILE_SNIPPET" >/dev/null <<EOF
# Added by Nexora setup_wsl_toolchain.sh — puts mlir-translate/mlir-opt on PATH.
case ":\$PATH:" in
    *":${LLVM_BIN}:"*) ;;
    *) PATH="${LLVM_BIN}:\$PATH" ;;
esac
export PATH
EOF
    sudo chmod 0644 "$PROFILE_SNIPPET"
    export PATH="${LLVM_BIN}:${PATH}"
    ok "PATH snippet written to ${PROFILE_SNIPPET}"
else
    warn "${LLVM_BIN} not found; mlir tools may be on PATH already"
fi

# --- Python environment -----------------------------------------------------
step "Setting up the Python environment"

# Resolve the repository root from this script's location so the script can
# be invoked from anywhere.
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
COMPILER_DIR="$(dirname "$SCRIPT_DIR")"
VENV_DIR="${COMPILER_DIR}/.venv-linux"

# A Linux-side venv separate from the Windows .venv. They cannot be shared:
# .venv holds Windows executables and a Windows-path pyvenv.cfg, so pointing
# Linux at it produces confusing "cannot execute binary file" failures.
if [[ ! -d "$VENV_DIR" ]]; then
    python3 -m venv "$VENV_DIR"
    ok "created venv at ${VENV_DIR}"
else
    ok "venv already exists at ${VENV_DIR}"
fi

"${VENV_DIR}/bin/python" -m pip install --quiet --upgrade pip
"${VENV_DIR}/bin/python" -m pip install --quiet -e "${COMPILER_DIR}[dev]"
ok "nexora-compiler installed editable with dev extras"

# --- Summary ----------------------------------------------------------------
step "Done"

cat <<EOF

  Linux venv:   ${VENV_DIR}
  Activate it:  source ${VENV_DIR}/bin/activate

  Verify the whole toolchain end to end, including a real RVV kernel
  cross-compiled and executed under QEMU:

      bash ${SCRIPT_DIR}/verify_toolchain.sh

  Open a new shell (or 'source ${PROFILE_SNIPPET}') so mlir-translate
  is on your PATH.

EOF
