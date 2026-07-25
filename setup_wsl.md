# Nexora Development Environment Setup

Nexora is developed across two environments on one machine, deliberately:

| Environment | Used for | Why |
|:---|:---|:---|
| **Windows** (`nexora-compiler/.venv`) | Dialect development, IR generation, lowering passes, the whole test suite | xDSL is pure Python and runs natively; fast edit-test loop with no WSL boundary crossing |
| **WSL2 Ubuntu 24.04** (`nexora-compiler/.venv-linux`) | `mlir-translate`, RISC-V cross-compilation, QEMU execution | MLIR tools and the RISC-V toolchain are Linux-only in practice |

Everything through **IR generation and lowering** works on Windows alone. You
only need WSL once the pipeline emits C and you want to compile and run it —
that is, from Phase 3's back half onward.

---

## Windows setup

```powershell
cd "d:\Varuna ai\nexora-compiler"
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -e ".[dev]"
.\.venv\Scripts\python.exe -m pytest
```

Expected: **157 passed**.

Verify the quality gates the project holds itself to:

```powershell
.\.venv\Scripts\python.exe -m pytest      # tests
.\.venv\Scripts\python.exe -m pyright     # types  -> 0 errors
.\.venv\Scripts\python.exe -m ruff check .  # lint  -> All checks passed!
```

> The editable install matters. Without it, `import nexora` only resolves
> because pytest injects the rootdir into `sys.path`, so anything that is not
> pytest — a script, a REPL, `mlir-opt` calling into Python — fails with
> `ModuleNotFoundError`.

---

## WSL2 setup

### 1. Install WSL2 with Ubuntu (skip if `wsl --list` already shows Ubuntu)

```powershell
wsl --install -d Ubuntu
```

### 2. Run the toolchain installer

From inside WSL:

```bash
cd "/mnt/d/Varuna ai"
bash nexora-compiler/scripts/setup_wsl_toolchain.sh
```

The script is idempotent — re-running it only installs what is missing. It
prompts for `sudo` once.

### 3. Verify end to end

```bash
bash nexora-compiler/scripts/verify_toolchain.sh
```

This does not merely check that binaries exist. It cross-compiles three C
kernels built from the exact `__riscv_*` intrinsics our RVV dialect emits —
one each for FP32, INT8 and FP16 — runs them under QEMU at **VLEN=128 and
VLEN=256**, and checks the numerical results. Passing means
`IR → emitc → C → riscv64 → execution` is proven, which is precisely the
Phase 3 pipeline.

---

## What gets installed, and why

| Component | Version | Role |
|:---|:---|:---|
| `mlir-20-tools` | 20.1.2 | `mlir-translate` lowers the emitc dialect to portable C |
| `clang-20` + `lld-20` | 20.1.2 | **Primary** RISC-V C compiler — full RVV 1.0 intrinsics incl. `zvfh` |
| `gcc-riscv64-linux-gnu` | 13.2.0 | Provides the sysroot/libc Clang targets; second reference compiler |
| `libc6-dev-riscv64-cross` | 2.39 | riscv64 headers and static libc |
| `qemu-user-static` | 8.2.2 | Runs riscv64 binaries with configurable VLEN |
| `qemu-system-misc` | 8.2.2 | Full-system riscv64 emulation (later phases) |

### Why two C compilers

Ubuntu 24.04 ships **only GCC 13.2** for riscv64 — there is no GCC 14 in the
archive. GCC 13 handles the FP32 and INT8 intrinsics our dialect emits, but
support for the **`zvfh`** extension — required by all five FP16 ops in the
RVV dialect — did not become solid until GCC 14. Clang 20 implements the full
RVV 1.0 intrinsic API including `zvfh`, so Clang is the default and GCC is
retained as a cross-check. Having two independent compilers is genuinely
useful: when generated code produces wrong numbers, compiling with both
distinguishes a bug in our codegen from a bug in one compiler.

`verify_toolchain.sh` treats a GCC FP16 failure as a **warning**, not an
error, for exactly this reason.

---

## Verified capability matrix

Measured on this toolchain, not assumed. Reproduce with
`bash nexora-compiler/scripts/verify_toolchain.sh` (17 passed, 0 failed).

| Precision | Clang 20 compile | GCC 13 compile | Executes under QEMU 8.2.2 |
|:---|:---:|:---:|:---:|
| FP32 | ✅ | ✅ | ✅ VLEN 128 + 256 |
| INT8 (quantized pipeline) | ✅ | ✅ | ✅ VLEN 128 + 256 |
| FP16 (`zvfh`) | ✅ | ❌ no `vfloat16m1_t` | ⚠️ **not executable** |

### FP16 cannot be executed on QEMU 8.2.2

QEMU 8.2.2 knows the *name* `zvfh` but does not implement the instructions.
Setting `zvfh=true` on the `rv64` model fails with `Property not found`, and
an FP16 vector kernel run under `-cpu max` dies with **SIGILL**. FP16 is
therefore **compile-verified only** here: Clang accepting the intrinsics
confirms our type model and intrinsic names are right, but the numerics are
unproven until either QEMU ≥ 9.x or real `zvfh`-capable hardware is
available. `verify_toolchain.sh` probes for the capability at runtime and
will start executing FP16 automatically on a newer QEMU — no edit needed.

> When writing capability probes, make the probe **consume its result**. An
> early version of this one discarded its output, so `-O2` eliminated the
> whole vector body: the binary executed no FP16 instructions, exited 0, and
> reported a QEMU without `zvfh` as having it.

### `vnclip` has two incompatible signatures

This one directly constrains Phase 3's lowering pass:

| Form | GCC 13 | Clang 20 |
|:---|:---:|:---:|
| `__riscv_vnclip_wx_i8m1(vs2, shift, vl)` | ✅ | ❌ too few arguments |
| `__riscv_vnclip_wx_i8m1(vs2, shift, vxrm, vl)` | ❌ `__RISCV_VXRM_RNU` undeclared | ✅ |

Clang implements the RVV 1.0 form with an explicit rounding mode; GCC 13
predates it, takes three arguments and reads the `vxrm` CSR instead. **No
single source form compiles on both.** Since `VnclipWxI8M1Op` carries a
`rounding_mode` property, the RVV→EmitC pass must select the call form per
target compiler. The verification kernel does this with a `__clang__`
preprocessor branch as a worked reference.

### Kernels must strip-mine

`vsetvl` returns `min(avl, VLMAX)`, **not** the requested length. At VLEN=128
a `vfloat32m1_t` holds 4 elements, so a kernel that assumes one vector covers
an 8-element array silently writes a prefix and leaves the rest untouched —
and passes at VLEN=256, where the array happens to fit. Every kernel must
loop:

```c
for (size_t i = 0; i < n; ) {
    size_t vl = __riscv_vsetvl_e32m1(n - i);
    /* ... process elements [i, i+vl) ... */
    i += vl;
}
```

This is the loop structure Phase 3's micro-kernel generator has to emit. The
verification kernels use array sizes larger than one vector register at both
tested VLENs specifically so a missing strip-mine cannot pass unnoticed.

---

## Version pinning

LLVM is pinned to major version **20** in both scripts. `mlir-translate`'s
emitc→C output is not contract-stable across LLVM major versions; an
unpinned upgrade could silently change the C we generate and therefore the
numbers it produces. Upgrading is a deliberate act: bump `LLVM_VERSION` in
both scripts, re-run verification, and confirm generated C is unchanged.

---

## Compiling generated code by hand

Once Phase 3 emits C, this is the manual path:

```bash
# FP32 / INT8 (rv64gcv)
clang-20 --target=riscv64-unknown-linux-gnu \
    -march=rv64gcv -mabi=lp64d \
    --sysroot=/usr/riscv64-linux-gnu --gcc-toolchain=/usr \
    -fuse-ld=lld -static -O2 kernel.c -o kernel

# FP16 additionally needs zvfh
clang-20 --target=riscv64-unknown-linux-gnu \
    -march=rv64gcv_zvfh -mabi=lp64d \
    --sysroot=/usr/riscv64-linux-gnu --gcc-toolchain=/usr \
    -fuse-ld=lld -static -O2 kernel_f16.c -o kernel_f16

# Run at a chosen vector length
qemu-riscv64-static -cpu rv64,v=true,vlen=256,vext_spec=v1.0 ./kernel
qemu-riscv64-static -cpu rv64,v=true,vlen=128,vext_spec=v1.0 ./kernel  # K230

# FP16 does NOT run on QEMU 8.2.2 — `zvfh=true` is rejected as an unknown
# property, and `-cpu max` dies with SIGILL. See the capability matrix above.
```

`-static` is deliberate: it avoids needing the riscv64 dynamic loader under
`qemu-user`, which is a common and confusing source of failures.

Running the *same* binary at both VLENs is the practical test of vector
length agnosticism — the property that lets one compiled kernel serve both
the K230 (128-bit) and the SpaceMiT K1 (256-bit).

---

## Troubleshooting

**`mlir-translate: command not found`**
Ubuntu installs LLVM under `/usr/lib/llvm-20/bin` without unversioned
symlinks. The installer writes `/etc/profile.d/nexora-llvm.sh` to add it to
`PATH`; open a new shell or `source /etc/profile.d/nexora-llvm.sh`.

**`cannot execute binary file` when using the venv in WSL**
You are pointing Linux at the Windows `.venv`, which holds Windows
executables. Use `.venv-linux` in WSL and `.venv` on Windows — they cannot
be shared.

**`bash: $'\r': command not found`**
A script picked up CRLF line endings. The repo has a `.gitattributes`
enforcing LF for `*.sh`; if you edited one with a Windows editor, run
`dos2unix` on it.

**QEMU reports an illegal instruction**
For FP32/INT8, the `-cpu` string is missing `v=true` and `vext_spec=v1.0`.
For FP16 this is expected and not fixable by flags — QEMU 8.2.2 does not
implement `zvfh` at all.

**A kernel passes at VLEN=256 but fails at VLEN=128**
Almost always a missing strip-mining loop. The larger vector register hides
the bug by covering the whole array in one iteration. See "Kernels must
strip-mine" above.
