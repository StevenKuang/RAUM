#!/usr/bin/env python3
"""Score one completed RAUM flight against the paper's cube cameras.

Use the evaluator environment, with both checkouts on PYTHONPATH. This
standalone diagnostic does not create or qualify a campaign cell.
"""

import argparse
import json
import math
from pathlib import Path

import numpy as np
import yaml

from activebench.common.camera import CameraIntrinsics
from activebench.configuration import file_digest, write_json
from activebench.eval.coverage import FrameObservation, coverage_from_frames_gpu
from activebench.eval.native_final import raum_alignment
from activebench.eval.surface_samples import SurfaceSamples
from activebench.realtime_campaign import _existing_raum_final_model

# The manifest installed by ActiveBench's scripts/install_evaluation.py.
PAPER_MANIFEST = "589b7da7ed898a9f62bb6386e76dc81fe5cea793c466725a0e4871fabada32ce"


def read(path):
    return json.loads(path.read_text())


def inside(root, name):
    path = (root / name).resolve(strict=True)
    if not path.is_relative_to(root) or not path.is_file():
        raise ValueError(f"expected a recorded file inside {root}")
    return path


def references(work, scene, level):
    path = work / "activebench-eval-manifest.json"
    if file_digest(path) != PAPER_MANIFEST:
        raise ValueError("Install the paper evaluation package in --work first.")
    records = read(path)["files"]
    name = f"configs/{scene}__{level}__s0.yaml"
    export, = [root for root in ("export", "export-ext") if f"{root}/{name}" in records]
    base = f"{export}/evaluation/prepared/assets"
    surface = f"{base}/surface/{scene}.npz"
    cube = f"{base}/eval/{scene}__s0/"
    files = [key for key in records if key.startswith(cube)]
    if not files:
        raise ValueError(f"no paper cube set for {scene}")
    for key in [surface, *files]:
        if file_digest(inside(work, key)) != records[key]["sha256"]:
            raise ValueError(f"reference changed: {key}")
    return work / surface, work / cube


def selection(frames):
    """The common backend uses the first exposure, then gaps of at least one second."""
    previous = last = -math.inf
    indices = []
    for index, frame in enumerate(frames):
        stamp = float(frame["time"])
        if not math.isfinite(stamp) or stamp <= previous:
            raise ValueError("exposure times must be finite and increasing")
        previous = stamp
        if stamp - last >= 1.0:
            indices.append(index)
            last = stamp
    if not indices:
        raise ValueError("empty recorded stream")
    return indices


def common_inputs(episode, out, stream, manifest, indices):
    """Keep the original RGB, evaluator depth and poses. No interpolation or re-render."""
    out.mkdir()
    frames = []
    for index in indices:
        frame = dict(stream["frames"][index])
        for key in ("file_path", "depth_path"):
            frame[key] = str(inside(episode, frame[key]))
        frames.append(frame)
    selected = dict(stream, frames=frames)
    write_json(out / "transforms_stream.json", selected)
    write_json(out / "transforms.json", selected)
    reconstruction = dict(manifest["reconstruction"], frames=frames, num_frames=len(frames),
                          transforms="transforms_stream.json", streamed_to_agent=False,
                          policy="recorded_greedy_minimum_gap_1s_v1", acquisition_budget_excluded=True)
    write_json(out / "manifest.json", dict(manifest, reconstruction=reconstruction))
    write_json(out / "selection.json", dict(source_frame_indices=indices,
                                            stream_sha256=file_digest(episode / "transforms_stream.json")))


def coverage(episode, stream, surface):
    samples = SurfaceSamples.load(surface)
    camera = CameraIntrinsics(width=stream["w"], height=stream["h"], fx=stream["fl_x"],
                              fy=stream["fl_y"], cx=stream["cx"], cy=stream["cy"])
    observations = (FrameObservation(np.asarray(f["transform_matrix"], dtype=float),
                                     np.load(inside(episode, f["depth_path"]), allow_pickle=False))
                    for f in stream["frames"])
    return coverage_from_frames_gpu(observations, samples.points, samples.normals, camera)


def score(directory, surface, cube, **native):
    from activebench.eval.retrain import RetrainConfig, run_retrain_eval

    settings = RetrainConfig(backend="native" if native else "gsplat",
                             run_name="native" if native else "common-gsplat",
                             train_iterations=0 if native else 3000, seed=0, eval_only=bool(native),
                             require_lpips=True, save_renders=True)
    result = run_retrain_eval(directory, surface, config=settings, eval_set_dir=cube, **native)
    metrics = result["appearance_per_stratum"]["all"]
    values = {key: float(metrics[key]) for key in ("psnr", "ssim", "lpips")}
    if not all(map(math.isfinite, values.values())):
        raise ValueError("nonfinite appearance score")
    return values


def check_deadline(clock, export):
    """The terminal copy may be saved later. Its source must already have been available."""
    deadline = clock["deadline_monotonic_s"]
    published = export["source"]["available_monotonic_s"]
    if (clock["final_sim_time"] != 300 or not math.isfinite(deadline) or not math.isfinite(published)
            or deadline != export["acquisition_deadline_monotonic_s"] or published > deadline
            or export["available_within_acquisition_budget"] is not True
            or export["final_optimization"] is not False):
        raise ValueError("the exported map does not meet the 300 s deadline contract")
    return deadline - published


def evaluate(run, work, out):
    episode = run / "episode"
    config = yaml.safe_load((run / "episode.yaml").read_text())
    scene, level = config["campaign"]["scene"], config["campaign"]["difficulty"]
    cleanup = read(run / "launcher-cleanup.json")
    checkpoint = read(run.with_name(run.name + "-checkpoint.json"))
    if (cleanup["normal_qualification"] is not True or cleanup["host_returncode"] != 0
            or checkpoint["complete"] is not True or Path(checkpoint["output"]).resolve() != run):
        raise ValueError("expected a completed, unmoved RAUM flight with its full checkpoint")
    manifest = read(episode / "manifest.json")
    stream_path = episode / "transforms_stream.json"
    before = file_digest(stream_path)
    stream = read(stream_path)
    if any(manifest["input_contract"][field] != "withheld" for field in ("pose", "depth")):
        raise ValueError("expected the sensor-only RAUM input contract")
    if (manifest["failure"] is not None or manifest["clock"]["mode"] != "realtime_wall_v1"
            or manifest["clock"]["termination_reason"] != "max_sim_time"
            or config["episode"]["max_sim_time"] != 300 or config["seed"] != 0
            or (stream["w"], stream["h"]) != (640, 480)
            or len(stream["frames"]) != manifest["reconstruction"]["num_frames"]):
        raise ValueError("expected a successful 300 s real-time flight at 640x480 and seed 0")
    late = [item["event"] for item in manifest.get("post_acquisition_method_events", [])
            if item["event"]["type"] == "error"]
    if late:
        print(f"Recorded {len(late)} error event(s) during cleanup. See the flight manifest.", flush=True)
    indices = selection(stream["frames"])
    surface, cube = references(work, scene, level)
    print(f"{scene} {level} | {len(stream['frames'])} recorded frames | {len(indices)} common views", flush=True)
    final = _existing_raum_final_model(run, checkpoint)
    model, transform, metadata = raum_alignment(episode, final, checkpoint)
    margin = check_deadline(manifest["clock"], read(Path(metadata["terminal_export_receipt"])))
    print(f"Authenticated {metadata['primitives']} Gaussians, published {margin:.3f} s before deadline", flush=True)
    if out is None:
        return
    if out.is_relative_to(run) or out.is_relative_to(work / "export") or out.is_relative_to(work / "export-ext"):
        raise ValueError("use a separate score directory")
    out.mkdir(parents=True, exist_ok=False)
    observed = coverage(episode, stream, surface)
    write_json(out / "coverage.json", observed)
    native = out / "deadline"
    native.mkdir()
    for name in ("transforms.json", "transforms_stream.json", "transforms_sensors.json", "manifest.json"):
        (native / name).symlink_to(inside(episode, name))
    deadline = score(native, surface, cube, native_model_path=model, native_model_metadata=metadata,
                     model_to_world=transform)
    print(f"Native PSNR at 300 s = {deadline['psnr']:.2f} dB", flush=True)
    common = out / "offline"
    common_inputs(episode, common, stream, manifest, indices)
    rebuilt = score(common, surface, cube)
    if file_digest(model) != metadata["sha256"] or file_digest(stream_path) != before:
        raise ValueError("source changed during scoring")
    report = dict(scene=scene, level=level, flight=str(run), cleanup_error_events=len(late),
                  published_before_deadline_s=margin, manifest_sha256=PAPER_MANIFEST,
                  stream_sha256=before, model_sha256=metadata["sha256"], recorded_frames=len(stream["frames"]),
                  common_views=len(indices), coverage_percent=100 * observed["overall"]["observed_frac"],
                  native_at_deadline=deadline, common_offline=rebuilt, trajectory=metadata["alignment"]["trajectory_metrics"])
    if not 0 <= report["coverage_percent"] <= 100:
        raise ValueError("invalid observed surface fraction")
    write_json(out / "scores.json", report)
    print(f"Common PSNR = {rebuilt['psnr']:.2f} dB | Coverage = {report['coverage_percent']:.1f}%")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("flight", type=Path)
    parser.add_argument("--work", type=Path, required=True, help="installed ActiveBench evaluation package")
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--out", type=Path, help="new directory for scores, models and renders")
    mode.add_argument("--check-only", action="store_true", help="check the capture, references and native export")
    args = parser.parse_args()
    if args.out and args.out.exists():
        parser.error(f"{args.out} already exists. Use a new directory.")
    evaluate(args.flight.resolve(strict=True), args.work.resolve(strict=True), args.out.resolve() if args.out else None)


if __name__ == "__main__":
    main()
