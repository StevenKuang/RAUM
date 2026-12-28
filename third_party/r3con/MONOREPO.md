# Maintained R3CON source snapshot

RAUM includes this fork of R3CON at upstream revision
`c3f5778ab5d9b8226c4511644842b180b9c326e8`. `SOURCE_MAP.json` records
the origin and SHA-256 of each retained source, configuration, notice and
header. The inventory excludes automatic notebook backups from the two
360 rasterizer trees. All translation units used in compilation retain
their hashes. The checkout includes upstream license notices and credits.
The current build records its own binary identities.

The backend retains its upstream top-level import roots `mapping`, `planning`,
`utils` and `simulator`. The owning method adds this directory
explicitly to its import path. `main.py`, `run.py` and `run.sh` retain their
standalone interfaces without the upstream viewer (`visualization/` and
`visualize.py` are not part of this fork; `use_gui` must stay false); scene paths and native dependencies must
still be supplied truthfully. Dataset/teaser ZIPs, generated artifacts, tests and
standalone historical evaluation/data-generation commands are excluded.

`envs/360-dn-diff-gaussian-rasterization` preserves the original checkout's
native build source. `native/cp312/360-dn-diff-gaussian-rasterization` and
`native/cp312/diff-gaussian-rasterization_2d` preserve the **actual qualified
CPython 3.12 build trees' sources**, including their Python wrappers, C++/CUDA
sources, GLM headers and licenses. Shared 360-renderer source files currently
match the checkout bytes, but their source locations/build ABI are separate
provenance identities. The 2D source is attributed to its actual Data build tree,
without guessing an unavailable Git commit.

No `.so`, object, generated build directory, nested Git metadata or extension
rebuild is included. Current installed CP312 binaries match the recorded Data
build binaries. They are existing external assets, not artifacts built from this
new path. Future rebuilds should use a verified disposable Data build copy and
emit a new source/compiler/binary manifest; numerical compatibility is not
inferred merely from copying the source tree.

Upstream runtime dependencies include Torch/CUDA, the two rasterizer packages,
Open3D, torchvision/torchmetrics, scipy, cv2, einops, jaxtyping, Pillow/imgviz and
OmegaConf/Hydra. Standalone GUI/simulator additionally require their declared
OpenGL/GLFW/PyGLM/Habitat dependencies. `mapping/utils.py` creates LPIPS(alex) on
CUDA at import, so a source compile or nonexecuting path-resolution check is not
a numerical/import/kernel qualification. Existing AlexNet backbone weights are
an external cache asset recorded in the source manifest; there is no separate
R3CON learned estimator checkpoint.

Standalone Replica scene YAMLs retain upstream relative `data/replica_v1/...`
mesh/stage/optional-valid-mask references. Those are external scene assets. The
ActiveBench adapter supplies its scene inputs independently and must not obtain
hidden scene geometry through these standalone settings.
