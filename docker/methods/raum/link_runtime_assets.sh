#!/bin/bash
# Resolve model files in the private source mount. Engines must match the
# input graphs, device, TensorRT and CUDA versions before the worker starts.
set -euo pipefail
DATA=${RAUM_DATA:-/data/methods/raum}
LINKDIR=${RAUM_PRETRAINED_DIR:-/tmp/raum-pretrained_models}
ROOT=${ACTIVEBENCH_ROOT:-/opt/activebench}
CHECKOUT_LINK="$ROOT/native/pretrained_models"
PY=/opt/venvs/active-recon-ros312/bin/python
args=(--onnx-dir "$DATA/onnx" --verify-only)
if [ -n "${RAUM_ENGINE_DIR:-}" ]; then args+=(--out "$RAUM_ENGINE_DIR"); fi
ENGINES=$("$PY" "$ROOT/docker/methods/raum/build_trt_engines.py" "${args[@]}")
# The MoGe loader checks its own bytes immediately before decoding the model.
# Here check the remaining model weights directly against the release catalog.
"$PY" -B - "$ROOT" "$DATA" <<'PYTHON'
import json, sys
from pathlib import Path
sys.path.insert(0, str(Path(sys.argv[1]) / 'scripts'))
from stage_raum_assets import WEIGHTS, verify_assets
weights = [w for w in json.loads(WEIGHTS.read_text())
           if w['kind'] == 'weights' and w['id'] != 'raum/moge-2-vitl-normal']
bad = verify_assets(Path(sys.argv[2]), weights)
if bad:
    sys.exit('Invalid weights: ' + ', '.join(bad))
PYTHON
mkdir -p "$LINKDIR"
link() {  # atomic replace of one link
  ln -sfn "$1" "$LINKDIR/.$2.$$" && mv -Tf "$LINKDIR/.$2.$$" "$LINKDIR/$2"
}
link "$DATA/pretrained_models/droid.pth" droid.pth
link "$ENGINES/droidnet_fnet_fp16.engine" droidnet_fnet_fp16.engine
link "$ENGINES/update_module_partial_fp16.engine" update_module_partial_fp16.engine
if [ ! -e "$CHECKOUT_LINK" ] && [ ! -L "$CHECKOUT_LINK" ] && [ "${1:-}" = --create-checkout-link ]; then
  ln -s "$LINKDIR" "$CHECKOUT_LINK"
fi
if [ "$(readlink -f "$CHECKOUT_LINK")" != "$(readlink -f "$LINKDIR")" ]; then
  echo "$CHECKOUT_LINK must be a link to $LINKDIR (ln -s $LINKDIR <checkout>/native/pretrained_models," \
       "or rerun with --create-checkout-link); it is: $(ls -ld "$CHECKOUT_LINK" 2>&1)" >&2
  exit 3
fi
printf 'Verified model and engine paths under %s and %s\n' "$DATA" "$ENGINES"
