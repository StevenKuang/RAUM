#!/usr/bin/env python3
"""Record PhoneStreamer and reconstruct while packets arrive, with an optional viewer."""
import argparse
import json
import os
from pathlib import Path
import random
import socket
import sys
import threading
import time

from reconstruct import ROOT, finish_run, load_config, prepare_image
from streaming.live import LiveBuffer
from streaming.phone import Recorder, receive, Frame, PacketBoundaryReset
from streaming.rgb_sampling import processed_frame, validate_max_rgb_fps


def receive_live(conn, recorder, handoff, report, on_event):
    """Drain a complete recorded prefix after a boundary reset; other errors stay fatal."""
    error = None
    try:
        with conn:
            receive(conn, recorder, on_event)
        report.update(capture_complete=True, capture_end_reason='eof')
    except PacketBoundaryReset as exc:
        reason = f'{type(exc).__name__}: {exc}'
        report.update(capture_complete=False, capture_end_reason=reason)
        print(f'Warning: phone connection interrupted ({reason}); draining the complete recorded prefix.',
              file=sys.stderr, flush=True)
    except BaseException as exc:
        error = exc
        report.update(capture_complete=False, capture_end_reason=f'{type(exc).__name__}: {exc}')
    finally:
        handoff.close(error)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--host', default='0.0.0.0')
    parser.add_argument('--port', type=int, default=9999)
    parser.add_argument('--session', type=Path, required=True, help='New directory for raw capture')
    parser.add_argument('--output', type=Path, required=True, help='New directory for reconstruction')
    parser.add_argument('--config', type=Path, default=ROOT/'config/iphone_omnidata_paper_online.yaml')
    parser.add_argument('--baseline', action='store_true')
    parser.add_argument('--prewarm', action='store_true', help='Load the DROID, MoGe and dynamics models before listening')
    parser.add_argument('--stride', type=int, default=1)
    parser.add_argument('--max-rgb-fps', type=float, default=10.0,
                        help='Retain the first raw RGB per anchored sensor-time bucket (default: 10 FPS); 0 processes all frames')
    parser.add_argument('--buffer', type=int, default=512)
    parser.add_argument('--max-pending', type=int, default=2048)
    parser.add_argument('--max-frame-age', type=float, default=0.0,
                        help='Experimental sensor-time backlog target; 0 preserves every frame')
    parser.add_argument('--max-frame-gap', type=float, default=0.5,
                        help='Maximum intentional RGB skip interval; natural capture gaps may be larger')
    parser.add_argument('--final-iterations', type=int, help='Override the selected preset refinement budget')
    cli = parser.parse_args()
    try:
        validate_max_rgb_fps(cli.max_rgb_fps, cli.stride)
    except ValueError as exc:
        parser.error(str(exc))
    if (cli.stride < 1 or cli.buffer < 48 or cli.max_pending < 2 or
            (cli.final_iterations is not None and cli.final_iterations < 0)):
        parser.error('Require stride >= 1, buffer >= 48, max-pending >= 2, final-iterations >= 0')
    if cli.max_frame_age < 0 or cli.max_frame_gap <= 0:
        parser.error('Require max-frame-age >= 0 and max-frame-gap > 0')
    cli.session, cli.output, cli.config = (p.resolve() for p in (cli.session, cli.output, cli.config))
    if cli.session.exists() or cli.output.exists() or cli.session == cli.output:
        parser.error('--session and --output must be distinct new directories')
    cfg = load_config(cli.config)
    cfg.setdefault('Dynamics', {})['enabled'] = not cli.baseline
    if cli.final_iterations is not None:
        cfg['opt_params']['position_lr_max_steps'] = cli.final_iterations
    cli.output.mkdir(parents=True)
    report = dict(status='waiting', dynamics_enabled=not cli.baseline, source='PhoneStreamer TCP')
    status_path = cli.output/'status.json'
    status_path.write_text(json.dumps(report, indent=2)+'\n')
    start = time.monotonic()
    conn = receiver = slam = None
    handoff = LiveBuffer(cfg['IMU']['imu_time_offset'], cli.max_pending,
                         cli.max_frame_age, cli.max_frame_gap, cli.max_rgb_fps)
    report.update(handoff.sampling_status(), processed_images=0,
                  processed_frames_manifest='processed_frames.jsonl')
    status_path.write_text(json.dumps(report, indent=2)+'\n')
    manifest = (cli.output/'processed_frames.jsonl').open('w')
    try:
        import cv2
        import numpy as np
        import torch
        import yaml
        sys.path.insert(0, str(ROOT/'estimator'))
        from estimator import Estimator
        os.chdir(ROOT)
        torch.multiprocessing.set_start_method('spawn', force=True)
        torch.manual_seed(0)
        np.random.seed(0)
        random.seed(0)
        config_path = cli.output/'config.yaml'
        config_path.write_text(yaml.safe_dump(cfg, sort_keys=False))
        prewarmed = None
        if cli.prewarm:
            from streaming.prewarm import prepare_models
            prewarmed = prepare_models(cfg,ROOT)
        with socket.socket() as server:
            server.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
            server.bind((cli.host, cli.port))
            server.listen(1)
            print(f'Listening on {cli.host}:{cli.port}; waiting for PhoneStreamer', flush=True)
            conn, address = server.accept()
        recorder = Recorder(cli.session)
        print(f'Connected: {address}; recording to {cli.session}', flush=True)
        start = time.monotonic()

        def consume(event, rows):
            handoff.consume(event, rows)
            if slam is not None and isinstance(event, Frame):
                slam.gs.publish_rgb(event.jpeg, event.t_ns)

        receiver = threading.Thread(target=receive_live, args=(conn, recorder, handoff, report, consume), daemon=True)
        receiver.start()
        args = argparse.Namespace(config=str(config_path), imagedir=str(cli.session/'images'),
            imu_is_si_seconds=True, weights=str(ROOT/'pretrained_models/droid.pth'),
            output=str(cli.output), buffer=cli.buffer, IMU_poseinit_after=20, gsmapping=True,
            droidvis=False, rerunvis=False, rerun_record=False, gsvis=False,
            gtdepthdir=None, skip_render_eval=True)
        args.prewarmed_models = prewarmed
        slam, timestamps = None, []
        pending = handoff.next_frame()
        source_index = 0
        while pending is not None:
            raw_source_index = handoff.last_delivered_source_index
            # Adaptive backlog skipping waits for metric IMU initialization;
            # the explicit RGB rate cap applies from the start of the stream.
            handoff.max_age_s = (cli.max_frame_age if slam is not None and slam.video.IMU_initialized else 0)
            # One-frame lookahead makes the final accepted frame a keyframe.
            following = handoff.next_frame()
            if source_index % cli.stride == 0 or following is None:
                stamp, width, height = pending
                path = cli.session/'images'/f'{stamp}.jpg'
                bgr = cv2.imread(str(path))
                if bgr is None or bgr.shape[:2] != (height, width):
                    raise ValueError(f'JPEG decode/dimensions do not match packet: {path}')
                camera = handoff.camera
                rgb, intrinsics = prepare_image(bgr, [camera.fx, camera.fy, camera.cx, camera.cy])
                imus = np.asarray(handoff.snapshot(), dtype=np.float64)
                imus[:, -3:] *= cfg['IMU'].get('imu_scale', 1.0)
                if slam is None:
                    args.imus, args.image_size = imus, list(rgb.shape[-2:])
                    slam = Estimator(args)
                else:
                    slam.video.imus = imus
                index = len(timestamps)
                slam.track(index, stamp/1e9, rgb, intrinsics, is_last=following is None)
                timestamps.append(stamp/1e9)
                manifest.write(json.dumps(processed_frame(index, path, stamp, raw_source_index,
                                                         following is None))+'\n')
                manifest.flush()
                report['processed_images'] = len(timestamps)
                if index % 20 == 0:
                    report.update(handoff.sampling_status())
                    report.update(status='tracking', processed_images=len(timestamps),
                                  keyframes=slam.video.counter.value,
                                  imu_initialized=bool(slam.video.IMU_initialized),
                                  pending_images=len(handoff.frames))
                    status_path.write_text(json.dumps(report, indent=2)+'\n')
                    print(f'frame={index} keyframes={slam.video.counter.value} '
                          f'imu_initialized={slam.video.IMU_initialized} pending={len(handoff.frames)}', flush=True)
            pending, source_index = following, source_index+1
        receiver.join(timeout=5)
        if slam is None or len(timestamps) < 12:
            raise ValueError('Stream ended before 12 synchronized frames were processed')
        slam.video.imus = np.asarray(handoff.snapshot(), dtype=np.float64)
        slam.video.imus[:, -3:] *= cfg['IMU'].get('imu_scale', 1.0)
        report.update(handoff.sampling_status())
        report.update(received=recorder.counts,
                      max_frame_age_target_s=cli.max_frame_age,
                      max_intentional_frame_gap_s=cli.max_frame_gap)
        finish_run(slam, timestamps, cli.output, report, start)
        if report.get('capture_complete') is False:
            report['status'] = 'completed_partial'
        print(f'Reconstruction saved to {cli.output}', flush=True)
    except BaseException as exc:
        report.update(status='failed', error=f'{type(exc).__name__}: {exc}', elapsed_s=time.monotonic()-start)
        raise
    finally:
        if conn is not None:
            try:
                conn.shutdown(socket.SHUT_RDWR)
            except OSError:
                pass
            conn.close()
        if receiver is not None:
            receiver.join(timeout=5)
        report.update(handoff.sampling_status())
        manifest.close()
        status_path.write_text(json.dumps(report, indent=2)+'\n')
        if slam is not None and report['status'] not in ('completed', 'completed_partial'):
            slam.gs.close_gui(wait=False)
    slam.gs.close_gui(wait=True)


if __name__ == '__main__':
    main()
