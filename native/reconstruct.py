#!/usr/bin/env python3
"""Reconstruct a PhoneStreamer recording or a calibrated RGB+IMU dataset."""
import argparse
import json
import os
from pathlib import Path
import random
import sys
import time

from streaming.dataset import inspect_dataset
from streaming.rgb_sampling import processed_frame, validate_max_rgb_fps

ROOT = Path(__file__).resolve().parent


def load_config(path):
    import yaml
    cfg = yaml.safe_load(Path(path).read_text())
    parent = cfg.pop('inherit_from', None)
    def merge(base, child):
        for k, v in child.items():
            if isinstance(v, dict) and isinstance(base.get(k), dict):
                merge(base[k], v)
            else:
                base[k] = v
        return base
    return merge(load_config(ROOT / parent), cfg) if parent else cfg


def prepare_image(image, calibration, undistort=False):
    """Shared offline/live RGB contract and scaled intrinsics."""
    import cv2
    import numpy as np
    import torch
    calibration = np.asarray(calibration, dtype=np.float64)
    if undistort and len(calibration) > 4:
        fx, fy, cx, cy = calibration[:4]
        image = cv2.undistort(image, np.array([[fx, 0, cx], [0, fy, cy], [0, 0, 1]]), calibration[4:])
    h, w = image.shape[:2]
    factor = (341*640/(h*w))**0.5
    hh, ww = int(h*factor)//8*8, int(w*factor)//8*8
    rgb = cv2.cvtColor(cv2.resize(image, (ww, hh)), cv2.COLOR_BGR2RGB)
    intrinsics = torch.tensor(calibration[:4], dtype=torch.float32)
    intrinsics[[0, 2]] *= ww/w
    intrinsics[[1, 3]] *= hh/h
    return torch.from_numpy(rgb).permute(2, 0, 1)[None], intrinsics[None]


def finish_run(slam, timestamps, out, report, start):
    """Finalize either input path and require an actual finite RGB+IMU map."""
    import numpy as np
    import torch
    report['monocular_prior'] = slam.filterx.prior_report()
    if hasattr(slam, 'mp_backend'):
        slam.video.pgobuf.stop()
        slam.mp_backend.join(timeout=5)
    trajectory = slam.terminate(inertial=bool(slam.video.IMU_initialized))
    report['finalization'] = slam.finalization_report
    report['pgba'] = dict(enabled=bool(slam.pgba),
        runs=slam.video.pgobuf.pgba_runs if slam.pgba else 0,
        loop_edges=slam.video.pgobuf.loop_edges if slam.pgba else 0)
    report['monocular_prior'] = slam.monocular_prior_report
    n = slam.video.counter.value
    states = dict(poses_cw=slam.video.poses[:n].cpu().numpy(),
                  velocities_w=slam.video.velos_w[:n].cpu().numpy(),
                  biases=slam.video.biass_w[:n].cpu().numpy(),
                  keyframe_ids=slam.video.tstamp[:n].cpu().numpy(),
                  intrinsics=slam.video.intrinsics[0].cpu().numpy()*8,
                  image_size=np.array(slam.args.image_size))
    np.savez_compressed(out/'states.npz', **states)
    np.savetxt(out/'trajectory.txt', np.column_stack((timestamps, trajectory)))
    gaussian_count, finite_gaussians = 0, None
    if slam.gsmapping:
        gaussians = slam.gs.gaussians
        gaussian_count = len(gaussians._xyz)
        finite_gaussians = bool(all(torch.isfinite(v).all() for v in
            [gaussians.get_xyz, gaussians.get_scaling, gaussians.get_rotation,
             gaussians.get_opacity, gaussians._features_dc, gaussians._features_rest]))
        gaussians.save_ply(str(out/'3dgs_final.ply'))
        # Post-activation, renderer-neutral export for external evaluators.
        # Preserve raw SH DC: converting it to clipped RGB would be lossy.
        def cpu(value):
            return value.detach().float().cpu().numpy()
        sh0 = cpu(gaussians._features_dc)
        np.savez_compressed(out/'gaussians.npz',
            centers=cpu(gaussians.get_xyz), scales=cpu(gaussians.get_scaling),
            quats_wxyz=cpu(gaussians.get_rotation),
            opacities=cpu(gaussians.get_opacity).reshape(-1),
            colors=np.clip(sh0[:, 0] * 0.28209479177387814 + 0.5, 0, 1),
            sh0=sh0, sh_rest=cpu(gaussians._features_rest),
            sh_degree=np.array(gaussians.active_sh_degree))
        visits = {int(k): v for k, v in slam.gs.final_frame_visits.items()}
        report['mapping_frames'] = len(slam.gs.viewpoints)
        report['final_frame_policy'] = slam.final_frame_policy
        report['final_view_visits'] = dict(used=sum(v > 0 for v in visits.values()),
                                         minimum=min(visits.values()), maximum=max(visits.values()))
        (out/'mapping_frame_visits.json').write_text(json.dumps(visits, indent=2)+'\n')
    report.update(status='completed', processed_images=len(timestamps), keyframes=n,
                  imu_initialized=bool(slam.video.IMU_initialized),
                  solver_calls=slam.video.solver_stats,
                  finite_states=bool(all(np.isfinite(v).all() for v in states.values())),
                  gaussian_count=gaussian_count, finite_gaussians=finite_gaussians,
                  elapsed_s=time.monotonic()-start)
    report['cuda_peak_allocated_gib'] = torch.cuda.max_memory_allocated() / 1024**3
    report['cuda_peak_reserved_gib'] = torch.cuda.max_memory_reserved() / 1024**3
    if (not report['imu_initialized'] or not report['finite_states']
            or not report['solver_calls']['inertial_ba_steps']
            or (slam.gsmapping and (not gaussian_count or not finite_gaussians))):
        raise RuntimeError('Run did not meet RGB+IMU reconstruction checks; inspect status.json')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument('--session', type=Path)
    source.add_argument('--imagedir', type=Path)
    parser.add_argument('--imufile', type=Path)
    parser.add_argument('--calib', type=Path)
    parser.add_argument('--config', type=Path)
    parser.add_argument('--output', type=Path)
    parser.add_argument('--baseline', action='store_true', help='Disable dynamic suppression with otherwise identical settings')
    parser.add_argument('--check-input', action='store_true', help='Validate data without importing PyTorch or launching reconstruction')
    parser.add_argument('--stride', type=int, default=1)
    parser.add_argument('--max-rgb-fps', type=float, default=10.0,
                        help='Retain the first raw RGB per anchored sensor-time bucket (default: 10 FPS); 0 processes all frames')
    parser.add_argument('--length', type=int, default=100000,
                        help='Limit the first N IMU-covered raw images before RGB sampling/stride')
    parser.add_argument('--buffer', type=int, default=512)
    parser.add_argument('--undistort', action='store_true')
    parser.add_argument('--final-iterations', type=int)
    parser.add_argument('--seed', type=int, default=0)
    parser.add_argument('--tracking-only', action='store_true')
    cli = parser.parse_args()
    try:
        validate_max_rgb_fps(cli.max_rgb_fps, cli.stride)
    except ValueError as exc:
        parser.error(str(exc))
    if cli.stride < 1 or cli.length < 2 or cli.buffer < 48:
        parser.error('Require stride >= 1, length >= 2 and buffer >= 48')
    if cli.final_iterations is not None and cli.final_iterations < 0:
        parser.error('--final-iterations cannot be negative')
    if cli.session:
        cli.imagedir = cli.session/'images'
        cli.imufile = cli.session/'imu.csv'
        cli.calib = cli.session/'calib.txt'
    if not cli.imufile or not cli.calib:
        parser.error('--imufile and --calib are required with --imagedir')
    cli.imagedir, cli.imufile, cli.calib = (p.resolve() for p in (cli.imagedir, cli.imufile, cli.calib))
    cfg = load_config(cli.config or ROOT/'config'/('iphone_omnidata_paper_online.yaml' if cli.session else 'rpng_dynamic.yaml'))
    cfg.setdefault('Dynamics', {})['enabled'] = not cli.baseline
    if cli.final_iterations is not None:
        cfg['opt_params']['position_lr_max_steps'] = cli.final_iterations
    frames, imus, calib, input_report = inspect_dataset(
        cli.imagedir, cli.imufile, cli.calib, cfg['IMU']['rgb_file_in_nanoseconds'],
        cfg['IMU']['imu_in_nanoseconds'], cfg['IMU']['imu_time_offset'], cli.max_rgb_fps)
    frame_sources = input_report.pop('selected_frame_sources')
    print(json.dumps(input_report, indent=2), flush=True)
    if cli.check_input:
        return
    if cli.output is None:
        parser.error('--output is required for reconstruction')
    limited = [(frame, source) for frame, source in zip(frames, frame_sources)
               if source['usable_source_index'] < cli.length][::cli.stride]
    frames = [frame for frame, _ in limited]
    frame_sources = [source for _, source in limited]
    if len(frames) < 12:
        parser.error('At least 12 synchronized images are required for visual warmup')
    if (not cli.tracking_only and cfg.get('Mapping', {}).get('final_frames') == 'all'
            and cfg['opt_params']['position_lr_max_steps'] < len(frames)):
        parser.error('All-frame mapping requires --final-iterations >= processed frame count')
    out = cli.output.resolve()
    out.mkdir(parents=True, exist_ok=False)
    report = {'status': 'starting', 'input': input_report, 'dynamics_enabled': not cli.baseline,
              'seed': cli.seed, 'rgb_sampling': input_report['rgb_sampling'],
              'raw_usable_length_limit': cli.length, 'stride': cli.stride,
              'scheduled_images': len(frames), 'processed_images': 0,
              'processed_frames_manifest': 'processed_frames.jsonl'}
    (out/'status.json').write_text(json.dumps(report, indent=2)+'\n')
    start = time.monotonic()
    slam = None
    manifest = (out/'processed_frames.jsonl').open('w')
    try:
        import yaml
        import cv2
        import numpy as np
        import torch
        import lietorch
        import raum_backends
        if not cli.baseline:
            import raum_dynamics
        sys.path.insert(0, str(ROOT/'estimator'))
        from estimator import Estimator
        torch.multiprocessing.set_start_method('spawn', force=True)
        os.chdir(ROOT)
        torch.manual_seed(cli.seed)
        np.random.seed(cli.seed)
        random.seed(cli.seed)
        # Downstream normalization receives exactly one seconds/SI conversion.
        imus = np.asarray(imus, dtype=np.float64)
        imus[:, -3:] *= cfg['IMU'].get('imu_scale', 1.0)
        cfg.pop('inherit_from', None)
        config_path = out/'config.yaml'
        config_path.write_text(yaml.safe_dump(cfg, sort_keys=False))
        args = argparse.Namespace(config=str(config_path), imagedir=str(cli.imagedir),
            imus=imus, imu_is_si_seconds=True, weights=str(ROOT/'pretrained_models/droid.pth'),
            output=str(out), buffer=cli.buffer, IMU_poseinit_after=20, gsmapping=not cli.tracking_only,
            droidvis=False, rerunvis=False, rerun_record=False, gsvis=False, gtdepthdir=None,
            skip_render_eval=True)
        calibration = np.array(calib, dtype=np.float64)
        for index, (path, stamp) in enumerate(frames):
            image = cv2.imread(str(path.resolve()))
            if image is None:
                raise ValueError(f'Cannot decode {path}')
            image, intrinsics = prepare_image(image, calibration, cli.undistort)
            if slam is None:
                args.image_size = list(image.shape[-2:])
                slam = Estimator(args)
            slam.track(index, stamp, image, intrinsics, is_last=index == len(frames)-1)
            source = frame_sources[index]
            manifest.write(json.dumps(processed_frame(index, path, source['source_timestamp_ns'],
                source['raw_source_index'], index == len(frames)-1))+'\n')
            manifest.flush()
            report['processed_images'] = index + 1
            if index % 20 == 0:
                print(f'frame={index}/{len(frames)} keyframes={slam.video.counter.value} imu_initialized={slam.video.IMU_initialized}', flush=True)
        finish_run(slam, [t for _, t in frames], out, report, start)
    except BaseException as exc:
        report.update(status='failed', error=f'{type(exc).__name__}: {exc}', elapsed_s=time.monotonic()-start)
        raise
    finally:
        manifest.close()
        (out/'status.json').write_text(json.dumps(report, indent=2)+'\n')
        if slam is not None and report['status'] != 'completed':
            slam.gs.close_gui(wait=False)
    print(f'Reconstruction saved to {out}', flush=True)
    slam.gs.close_gui(wait=True)


if __name__ == '__main__':
    main()
