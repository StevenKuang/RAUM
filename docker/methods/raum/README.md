# RAUM image

The ActiveBench CLI calls `docker/raum.sh setup`. See the
[installation guide](../../../docs/INSTALL.md) for launch commands.

The [Dockerfile](Dockerfile) starts with the ActiveBench simulator and
evaluator. It builds the CUDA extensions in a separate stage, leaving the
method environment and verified modules in the final image. It does not need
any other baseline.

| In the container | Contents |
| --- | --- |
| `/opt/venvs/active-recon-ros312` | Method interpreter, PyTorch 2.8.0 with CUDA 12.8 and TensorRT 10.13 |
| `/opt/raum-native` | Native modules, wheels and build records |
| `/opt/activebench` | Temporary copy of the two source trees and matching worker |
| `/data/methods/raum` | Model files and the engines for this GPU |
| `/work` and `/out` | Persistent setup files and run outputs |

The launcher makes the estimator's model links in the temporary mount.
Use `docker/raum.sh check` to test imports, kernels, TensorRT inference and
priors on an idle GPU. See [runtime checks](../../../docs/BACKENDS.md),
[package sources](locks/PROVENANCE.md) and [weight terms](weights.json).
