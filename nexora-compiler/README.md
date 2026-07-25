# Nexora Compiler

Nexora Compiler is an MLIR/xDSL-based compiler for deploying neural-network
inference on power-constrained RISC-V edge targets. It lowers model workloads
to hardware-aware RISC-V Vector (RVV) and Gemmini intermediate representations
before later compilation stages emit portable C with target intrinsics.

## Development status

Phase 1 (foundation) and Phase 2 (custom RVV and Gemmini dialects) are
complete: **24 RVV operations** across FP32/FP16/INT8/INT16/INT32 and **10
Gemmini operations** for systolic-array scratchpad, DMA and compute
scheduling. Micro-kernel generation, lowering passes, model ingestion and the
runtime are later phases — see [`../tracker.md`](../tracker.md).

## Development setup

Use Python 3.10 or newer, then install the project with its development tools:

```powershell
python -m pip install -e ".[dev]"
python -m pytest
```

The editable install is required, not optional. Without it `import nexora`
only resolves because pytest injects the rootdir into `sys.path`, so scripts,
REPL sessions and external tooling fail with `ModuleNotFoundError`.

## Quality gates

Three gates, all of which must pass:

```powershell
python -m pytest        # 157 passed
python -m pyright       # 0 errors, 0 warnings
python -m ruff check .  # All checks passed!
```

CI enforces these on Ubuntu and Windows across Python 3.10 and 3.13.

Of the tests, 42 are IR round-trip tests: every operation registered in
either dialect is printed, re-parsed and re-printed, and the results compared
byte-for-byte. `op.verify()` alone checks operand constraints without ever
exercising the printer or parser, which is how an entire class of
unparseable-IR defect stayed hidden. A coverage test fails if an operation is
added without a round-trip case.

## Toolchain

Host-side tests validate the Python IR definitions and need no RISC-V board
or cross-compiler. To compile and run generated code you need the Linux
toolchain:

```bash
bash scripts/setup_wsl_toolchain.sh   # installs LLVM 20, Clang, RISC-V GCC, QEMU
bash scripts/verify_toolchain.sh      # cross-compiles + runs RVV kernels under QEMU
```

`verify_toolchain.sh` compiles C kernels built from the exact `__riscv_*`
intrinsics this dialect emits and runs them at VLEN=128 and VLEN=256,
checking numerical results — proving vector-length agnosticism rather than
assuming it.

The package targets RISC-V with the Vector extension (`rv64gcv`). FP16
kernels additionally require `zvfh`, which needs Clang 20 — the GCC 13.2 that
Ubuntu 24.04 ships predates solid `zvfh` support. See
[`../setup_wsl.md`](../setup_wsl.md) for the full rationale.
