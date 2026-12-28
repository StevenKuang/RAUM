#!/usr/bin/env bash
# Host launcher for the two sibling checkouts. See docs/INSTALL.md.
set -euo pipefail
ROOT=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)
AB=${ACTIVEBENCH_ROOT:-"$(dirname "$ROOT")/ActiveBench"}
DATA=${ACTIVEBENCH_DATA_DIR:-"$AB/data"}
WORK=${ACTIVEBENCH_WORK_DIR:-"$AB/work"}
OUT=${ACTIVEBENCH_OUT_DIR:-"$AB/runs"}
ENGINE=${ACTIVEBENCH_ENGINE:-docker}
case "$ENGINE" in
    docker) PREFIX=${ACTIVEBENCH_IMAGE_PREFIX:-} ;;
    podman) PREFIX=${ACTIVEBENCH_IMAGE_PREFIX:-localhost/} ;;
    *) echo "Use Docker or Podman." >&2; exit 2 ;;
esac
IMAGE=${RAUM_IMAGE:-"${PREFIX}raum"}
P=/opt/venvs/active-recon-ros312/bin/python
M=docker/methods/raum
cmd=${1:-help}
case "$cmd" in
    setup|check|run|recipe|paper|score) shift ;;
    *) echo "Usage: docker/raum.sh setup | check | run SCENE LEVEL [--out NAME] [--config FILE] [--prepare-only] [--ros-sensor-payloads]"
       echo "       docker/raum.sh recipe SCENE LEVEL [--out NAME] | score NAME | paper ARGS..."
       case "$cmd" in help|-h|--help) exit 0 ;; *) exit 2 ;; esac ;;
esac
test -x "$AB/docker/run.sh" || { echo "Set ACTIVEBENCH_ROOT to the ActiveBench checkout." >&2; exit 2; }
AB=$(realpath "$AB")
export ACTIVEBENCH_DATA_DIR="$DATA" ACTIVEBENCH_WORK_DIR="$WORK" ACTIVEBENCH_OUT_DIR="$OUT"
# Both working trees stay untouched. Each invocation sees saved edits and a
# private directory for generated files and the GPU-specific model link.
stage=$(mktemp -d)
trap 'rm -rf -- "$stage"' EXIT
tree="$stage/src"
if [ "$cmd" = setup ]; then
    "$AB/docker/activebench.sh" ensure bench
    "$ENGINE" build -f "$ROOT/$M/Dockerfile" --target method \
        --build-arg "BASE_IMAGE=${PREFIX}activebench" --build-arg "BUILD_JOBS=${BUILD_JOBS:-4}" \
        -t "$IMAGE" "$ROOT"
    python3 "$ROOT/scripts/stage_raum_assets.py" --fetch --dest "$DATA/methods/raum"
    python3 "$AB/docker/fetch_weights.py" --data "$DATA" evaluator
fi
image_id=$("$ENGINE" image inspect --format '{{.Id}}' "$IMAGE") || {
    echo "Run docker/raum.sh setup first." >&2; exit 1; }
image_id=${image_id#sha256:}
[[ "$image_id" =~ ^[0-9a-f]{64}$ ]] || { echo "Invalid image ID" >&2; exit 1; }
record="$WORK/raum/$image_id"
export RAUM_IMAGE_ID="$image_id"
prepare=(python3 "$ROOT/scripts/prepare_checkout.py" --activebench "$AB" --dest "$tree")
if [ "$cmd" != setup ]; then prepare+=(--record "$record"); fi
sources=$("${prepare[@]}")
mounts=(--engine "$ENGINE" --image "$IMAGE" --src "$tree" --data "$DATA" --work "$WORK" --out "$OUT")
inside() { "$AB/docker/run.sh" "${mounts[@]}" -- env "RAUM_SOURCE_REVISIONS=$sources" "$@"; }
cpu() { "$AB/docker/run.sh" "${mounts[@]}" --no-gpu -- env "RAUM_SOURCE_REVISIONS=$sources" "RAUM_IMAGE_ID=$image_id" "$@"; }
linked() {
    inside bash -ec 'bash docker/methods/raum/link_runtime_assets.sh --create-checkout-link; exec "$@"' raum "$@"
}
case "$cmd" in
    setup)
        cpu "$P" scripts/freeze_raum_abi.py
        "$AB/docker/run.sh" "${mounts[@]}" --rw-data -- "$P" "$M/build_trt_engines.py"
        mkdir -p "$record"
        for file in cached_worker.py native_terminal_worker.py manifest.json; do
            if [ ! -L "$record/$file" ] && cmp -s "$tree/src/raum/native/abi312_multiarch_v1/$file" "$record/$file"; then continue; fi
            cp "$tree/src/raum/native/abi312_multiarch_v1/$file" "$record/.$file.$$"
            mv -fT "$record/.$file.$$" "$record/$file"
        done
        echo "RAUM ready. Try docker/raum.sh run apartment_1 d1 --out first" ;;
    check)
        cpu "$P" scripts/backend_sources.py --out /tmp/raum-worker.json
        linked bash "$M/smoke.sh" ;;
    run|recipe)
        [ "$#" -ge 2 ] || { echo "Expected a scene and activity level" >&2; exit 2; }
        scene=$1
        args=()
        while [ "$#" -gt 0 ]; do
            case "$1" in
                --config|--config=*)
                    if [ "$1" = --config ]; then shift; config=${1:-}; else config=${1#--config=}; fi
                    if [[ "$config" != /* && ! -f "$config" ]]; then config="$ROOT/$config"; fi
                    [ -f "$config" ] || { echo "Missing YAML recipe: $config" >&2; exit 2; }
                    # Hand a single explicitly selected file to the existing parser.
                    cp -- "$config" "$tree/.launch.yaml"
                    args+=(--config .launch.yaml) ;;
                *) args+=("$1") ;;
            esac
            shift
        done
        set -- "${args[@]}"
        if [ "$cmd" = recipe ]; then
            cpu "$P" scripts/raum_flight.py "$@" --image --recipe-only --campaign-config
        else
            if [[ " $* " == *" --prepare-only "* ]]; then
                cpu "$P" scripts/raum_flight.py "$@" --image
            else
                # The actual flight verifies the same source tree before acquisition.
                ACTIVEBENCH_SRC="$tree" ACTIVEBENCH_IMAGE="$IMAGE" "$AB/docker/activebench.sh" fetch --scenes "$scene"
                linked "$P" scripts/raum_flight.py "$@" --image
            fi
        fi ;;
    score)
        [[ $# == 1 && "$1" =~ ^[a-zA-Z0-9][a-zA-Z0-9_.-]*$ ]] || { echo "Expected the flight name" >&2; exit 2; }
        inside /opt/conda/envs/bencheval/bin/python scripts/score_flight.py "/out/$1" --work /work --out "/out/$1-scores" ;;
    paper)
        case "${1:-}" in
            freeze)
                # The campaign records the same link name as a flight. No
                # model or GPU is opened while the plan is being prepared.
                ln -s /tmp/raum-pretrained_models "$tree/native/pretrained_models"
                cpu bash docker/paper.sh "$@" ;;
            table) cpu bash docker/paper.sh "$@" ;;
            install) echo "Use ActiveBench/docker/activebench.sh paper install SCENE for gated references." >&2; exit 2 ;;
            *) linked bash docker/paper.sh "$@" ;;
        esac ;;
esac
