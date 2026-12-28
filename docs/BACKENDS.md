# What the launcher checks

Use [the installation guide](INSTALL.md) for a first flight. The checks below
explain which changes need a new build.

| Change | What to do |
| --- | --- |
| Python in `src/raum/` outside the native adapters, including a new file | Save it and launch a fresh run. |
| Method parameters or `configs/raum_native.yaml` | Use a separate YAML file and a new output name. The resolved inputs are recorded. |
| GPU model or TensorRT version | Prepare engines for that device with `activebench install raum`. Keep different builds in separate data directories. |
| Protected worker or estimator implementation | Treat it as a new variant. Review the affected source pins and interfaces before installing the variant. |
| Compiler input, CUDA target or CPython ABI | Rebuild for the new target and verify its modules. A change to a digest alone cannot establish compatibility. |

## During setup

The [image recipe](../docker/methods/raum/Dockerfile) installs a separate
CPython 3.12 environment. The build checks the [estimator inputs](../src/raum/native/abi312_v1/manifest.json)
and the renderer sources in the [R3CON source map](../third_party/r3con/SOURCE_MAP.json).
It verifies CUDA code and dynamic libraries, then records the installed modules
in `/opt/raum-native/receipts/`. The assembly cache and the IMU integrator
have their own required loader fields.

The [installation check](../scripts/freeze_raum_abi.py) compares the actual
20 extensions with build receipts, Python imports, wheel files and CUDA targets.
It derives two adapters from the source templates. The launcher stores these
and the matching module identities in `ActiveBench/work/raum/<image-id>/`.
The templates alone cannot authorize a binary. No files need to be committed.

The [model catalog](../docker/methods/raum/weights.json) gives the URL, terms,
size and SHA-256 for each downloaded file. The two TensorRT engines are built
locally and tested at minimum, typical and maximum input sizes. Their record
binds the engine files to the ONNX inputs, device and library versions.

## During a flight

The launcher mounts a private snapshot at `/opt/activebench`. It checks the
installed adapters against the source templates. The worker checks its bound
Python and compiled modules, including their origins. The model loader checks
the weights and the runtime checks the device-specific engine identities.
Build-only headers stay out of the flight directory.

Each run records its effective config, episode and source identity. The
terminal checkpoint still authenticates the exported reconstruction.
A frozen campaign refuses changed inputs on resume. Keep a separate plan
and a distinct name for each variant you report.

If verification fails, compare the named input with its source and the selected
image. Retain the failed run. Never replace a recorded digest with one taken
from an unknown file.
