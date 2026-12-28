# Uncertainty reduction v1

Explicit experimental module `raum_dynamics_reduce_v1`; stock sources, installed
binaries and ABI manifests remain untouched. See `source_map.json` for exact
parent hashes. The CUDA copy retains upstream copyright/license notices.

`step` replaces only affine-gradient accumulation with two passes: compute q
once, then one 256-thread block per frame/channel, including bias. Each thread
strides contiguous pixels, followed by warp/shared-memory reduction and division
by H*W. The following mean over frames and optimizer expression stay unchanged.
Addition order differs; numerical gates are required. `step_atomic` retains the
parent atomic path for diagnostics. `linear_gradient_test(grad, features, logits,
kx, atomic=False)` returns per-selected-frame/channel gradients and supports
reordered/repeated/nonidentity frame indices. It includes q allocation and both
launches in the optimized path. No explicit synchronization or fast-math is added.

Build with the qualified absolute interpreter into a **fresh external directory**:

```bash
CUDA_HOME=$CUDA_HOME MAX_JOBS=4 TORCH_CUDA_ARCH_LIST=12.0 $PYTHON native/native_variants/uncertainty_reduce_v1/setup.py build_ext --build-temp /ABS/FRESH/build-temp --build-lib /ABS/FRESH/lib
```

Use the qualified CUDA 12.8 conda toolkit above, not system CUDA 13.1. Setup
adds CUDA_HOME/targets/x86_64-linux/include and lib explicitly.

Record toolchain, source hashes, binary hash and build output; no build has been
performed by this implementation task. CUDA driver requires a JSON manifest:

```json
{"binary_path":"/ABS/FRESH/lib/raum_dynamics_reduce_v1...so",
 "binary_sha256":"SHA256",
 "stock_binary_path":"/ABS/installed/raum_dynamics...so",
 "stock_binary_sha256":"STOCK_SHA256", "source_sha256":{"/ABS/source.cu":"SHA256"}}
```

CPU tests (NumPy only, no Torch import):

```bash
$PYTHON native/native_variants/uncertainty_reduce_v1/test_micro.py
```

CUDA tests are explicit and must be scheduled by the parent with exclusive GPU
ownership. Pass `--cuda --build-root /ABS/FRESH --manifest /ABS/manifest.json
--executable $PYTHON
--output /ABS/receipt.json`. Optional repeatable `--capture /ABS/capture.pt`
adds installed-stock/rebuilt-atomic/reduced real-operand full-step checks, 10-step fixed-geometry feedback against all three providers, and atomic
self-noise. Captures contain `inputs` (the eight step tensors in API order) and
`hyperparameters` (gamma_data,gamma_prior,lr,weight_decay,collect_losses).
`--capture-only` skips the already-qualified synthetic math/full-step matrix for
a later capture gate (malformed checks remain). Both stock and candidate binary
hashes are verified before loading. Per-output max/RMS errors for all six outputs
(including mutated u/theta) are retained relative to the installed stock.
`--benchmark` adds warmed CUDA-event median timings for full steps and both
complete linear paths using ones J_total on real feature dimensions. Linear timing covers the entire checked API, including index bounds-check
synchronizations, allocations, q and reduction; it is not pure kernel timing.
Full-step timing compares installed stock, rebuilt atomic and candidate and
includes input clones equally in all arms; report this overhead rather
than treating it as kernel-only timing. All timing synchronization is isolated
from phone replay. No automatic acceptance of a timing gate is implemented.

The CPU finite difference tests establish only reference math. CUDA mode checks
the predeclared 2e-6 + 2e-5*mean(abs(pixel contribution)) per-output bound and
full-step atol1e-5/rtol2e-4; failures raise and stop. Runtime errors retain failed
terminal output rather than writing a success receipt. Matched replay and quality
acceptance belong to the parent experiment PLAN, not this driver.
