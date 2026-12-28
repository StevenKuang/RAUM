"""Play recorded RAUM evidence in RViz without running the method or Habitat."""
import argparse
from bisect import bisect_left, bisect_right
import json
from pathlib import Path
import random
import subprocess
import tempfile
import time

import yaml

from activebench.configuration import expand_text

ROOT = Path(__file__).resolve().parents[4]
DEFAULT_RUNS = Path(expand_text('${ACTIVEBENCH_DATA}/raum_runs'))   # runtime.output_root of configs/working.yaml


def resolve_episode(value=None, runs_dir=DEFAULT_RUNS):
    if str(value) == 'latest':
        value = None
    if value is not None:
        episode = Path(value).expanduser().resolve()
        if not (episode / 'manifest.json').is_file() and (episode / 'episode').is_dir():
            episode /= 'episode'
    else:
        completed = sorted(Path(runs_dir).glob('*/episode/manifest.json'))
        if not completed:
            raise FileNotFoundError('No completed RAUM recording in ' + str(runs_dir))
        episode = completed[-1].parent.resolve()
    manifest = episode / 'manifest.json'
    if not manifest.is_file():
        raise ValueError('Playback requires a completed episode manifest: ' + str(episode))
    if manifest.stat().st_size > 64 * 1024**2:
        raise ValueError('Episode manifest exceeds playback bound')
    payload = json.loads(manifest.read_text())
    clock = payload['clock']
    if clock.get('mode') != 'realtime_wall_v1':
        raise ValueError('This player requires a realtime_wall_v1 recording')
    epoch = float(clock['epoch_monotonic_s'])
    end = min(float(clock['deadline_monotonic_s']), float(clock['acquisition_stop_monotonic_s']))
    if not 0 <= epoch < end < float('inf'):
        raise ValueError('Invalid recorded acquisition interval')
    return episode, epoch, end - epoch


def viewer_settings(episode):
    recipe_path = Path(episode).parent / 'recipe.yaml'
    if not recipe_path.is_file():
        raise FileNotFoundError('Recorded viewer recipe is missing: ' + str(recipe_path))
    settings = yaml.safe_load(recipe_path.read_text())['viewer']
    mesh = Path(expand_text(settings['mesh']))   # a recorded recipe keeps the recipe's ${ACTIVEBENCH_DATA}/... text
    mesh = mesh if mesh.is_absolute() else ROOT / mesh
    if not mesh.is_file() or len(settings['intrinsics']) != 6:
        raise ValueError('Recorded viewer mesh/calibration is unavailable')
    return mesh, settings['intrinsics']


def observer_class():
    """Import ROS only for the actual viewer, keeping CLI/config checks CPU-only."""
    from activebench.visualization.node import ObserverNode, SCENE, delete_markers
    from activebench.visualization.playback import ReplayLedger
    from nav_msgs.msg import Path as RosPath
    from raum.replay_reader import ReplayGaussianReader
    import numpy as np

    class PlaybackObserver(ObserverNode):
        stamp_policy = 'offline_presentation_wall_time; original source times retained in metadata'
        preserves_measurement_stamp = False

        def __init__(self, args, clock):
            self.playback_clock = clock
            self._seek_generation = None
            super().__init__(args)
            from raum.visualization import decode_current_pose
            self.ledger = ReplayLedger(args.episode, clock, estimate_decoder=decode_current_pose,
                max_path_points=args.max_path_points)
            self.map_reader = ReplayGaussianReader(args.episode, clock)
            self.map_timer = self.create_timer(1., self.map_tick)

        def stamp(self, episode_time, epoch=None):
            # DDS/TF presentation clock never moves backwards on a seek. Source
            # times stay in the recorded ledger, map metadata and shared HUD.
            return self.get_clock().now().to_msg()

        def _map_status(self, now):
            status = super()._map_status(self.playback_clock.now_monotonic_s)
            status.update(mode='recorded-playback', playback_cursor_s=self.playback_clock.cursor_s,
                playback_speed=self.playback_clock.speed,
                source_timestamps='original recording', ros_stamps='presentation wall clock')
            return status

        def _reset_seek(self):
            generation = self.playback_clock.generation
            if self._seek_generation == generation:
                return False
            self._seek_generation = generation
            self.ledger.poll()
            self.last_pose = self.last_rgb = self.last_estimate = None
            self.cached_rgb = self.last_rgb_dimensions = None
            self.last_generation = self.ledger.generation
            self.last_renderability_key = None
            self.last_candidates_key = self.last_actor_key = None
            self.last_path_at = self.last_status_at = self.last_console_at = -1e30
            self.markers_pub.publish(delete_markers(SCENE))
            self.actors_pub.publish(delete_markers(SCENE))
            from activebench.visualization.node import MAP_FRAME
            self.candidates_pub.publish(delete_markers(MAP_FRAME))
            path = RosPath()
            path.header.frame_id, path.header.stamp = SCENE, self.stamp(0.)
            self.path_pub.publish(path)
            blank = self._image(np.full((1, 1, 3), 115, np.uint8), self.stamp(0.))
            blank.header.frame_id = self.optical_frame
            self.rgb_pub.publish(blank)
            self._clear_map('OFFLINE REPLAY: selecting recorded state')
            return True

        def tick(self):
            changed = self._reset_seek()
            super().tick()
            if changed:
                self.map_tick()

        def map_tick(self):
            self._reset_seek()
            self.ledger.poll()
            return super().map_tick()

    return PlaybackObserver


class PlaybackControls:
    """A small desktop transport control; no recording or algorithm side effects."""
    def __init__(self, clock, frame_times, episode):
        import tkinter as tk
        from tkinter import ttk
        self.clock, self.frame_times = clock, frame_times
        self.root = tk.Tk()
        self.root.title('RAUM recorded playback')
        self.root.geometry('950x220')
        self.running = True
        self.dragging = self.updating = False
        self.root.protocol('WM_DELETE_WINDOW', self.close)
        ttk.Label(self.root, text='OFFLINE REPLAY  |  ' + str(episode.parent.name)).pack(anchor='w', padx=14, pady=(12, 6))
        row = ttk.Frame(self.root)
        row.pack(fill='x', padx=14)
        self.play_button = ttk.Button(row, text='Play', command=self.toggle)
        self.play_button.pack(side='left')
        ttk.Button(row, text='Start', command=lambda: self.seek(0.)).pack(side='left', padx=5)
        ttk.Button(row, text='Previous frame', command=lambda: self.step(-1)).pack(side='left', padx=5)
        ttk.Button(row, text='Next frame', command=lambda: self.step(1)).pack(side='left', padx=5)
        self.speed = tk.StringVar(value=str(clock.speed))
        box = ttk.Combobox(row, textvariable=self.speed, values=('0.25', '0.5', '1.0', '2.0', '4.0'), width=6, state='readonly')
        box.pack(side='left', padx=(15, 4))
        box.bind('<<ComboboxSelected>>', lambda event: clock.set_speed(float(self.speed.get())))
        ttk.Label(row, text='x speed').pack(side='left')
        self.time_label = ttk.Label(row)
        self.time_label.pack(side='right')
        self.slider = ttk.Scale(self.root, from_=0., to=clock.duration_s, command=self.slider_changed)
        self.slider.pack(fill='x', padx=16, pady=14)
        self.slider.bind('<ButtonPress-1>', self.drag_start)
        self.slider.bind('<ButtonRelease-1>', self.drag_end)
        self.slider.bind('<KeyRelease>', lambda event: self.seek(self.slider.get()))
        ttk.Label(self.root, text='Drag to seek. Saved Gaussian states replay at their original availability time.\n'
            'Earlier KF images/candidates may be unavailable in recordings made without full debug retention.').pack(anchor='w', padx=14)
        self.refresh()

    def toggle(self):
        self.clock.pause() if self.clock.playing else self.clock.play()

    def seek(self, value):
        self.clock.pause()
        self.clock.seek(float(value))

    def step(self, direction):
        if not self.frame_times:
            return
        cursor = self.clock.cursor_s
        index = bisect_right(self.frame_times, cursor + 1e-9) if direction > 0 else bisect_left(self.frame_times, cursor - 1e-9) - 1
        self.seek(self.frame_times[max(0, min(len(self.frame_times)-1, index))])

    def slider_changed(self, value):
        if self.dragging:
            self.time_label.configure(text='%.2f / %.2f s' % (float(value), self.clock.duration_s))

    def drag_start(self, event):
        self.dragging = True
        self.clock.pause()

    def drag_end(self, event):
        self.dragging = False
        self.seek(self.slider.get())

    def refresh(self):
        self.play_button.configure(text='Pause' if self.clock.playing else 'Play')
        value = self.slider.get() if self.dragging else self.clock.cursor_s
        self.time_label.configure(text='%.2f / %.2f s' % (value, self.clock.duration_s))
        if not self.dragging:
            self.updating = True
            self.slider.set(self.clock.cursor_s)
            self.updating = False

    def close(self):
        self.running = False
        self.root.destroy()


def replay_layout(filename, directory):
    """Use deletable camera markers; Pose displays cannot clear on a rewind."""
    from activebench.visualization.__main__ import viewer_layout
    source = viewer_layout(filename, diagnostic_images=True, output_dir=directory)
    payload = yaml.safe_load(source.read_text())
    for display in payload['Visualization Manager']['Displays']:
        if display.get('Class') == 'rviz_default_plugins/Pose':
            display['Enabled'] = False
    target = Path(directory) / filename
    target.write_text(yaml.safe_dump(payload, sort_keys=False))
    return target


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--episode', type=Path, help='exact episode or run directory; default newest completed RAUM recording')
    parser.add_argument('--runs-dir', type=Path, default=DEFAULT_RUNS)
    parser.add_argument('--rviz', action='store_true', help='open reference and estimated RViz views')
    parser.add_argument('--start', type=float, default=0.)
    parser.add_argument('--speed', type=float, default=1.)
    parser.add_argument('--autoplay', action='store_true')
    parser.add_argument('--domain-id', type=int, help='isolated DDS domain, default a random domain from 120 to 220')
    args = parser.parse_args(argv)
    episode, epoch, duration = resolve_episode(args.episode, args.runs_dir)
    mesh, intrinsics = viewer_settings(episode)
    domain = args.domain_id if args.domain_id is not None else random.randrange(120, 221)
    if not 0 <= domain <= 232:
        parser.error('--domain-id must be between 0 and 232')
    import os
    os.environ['ROS_DOMAIN_ID'] = str(domain)
    from activebench.visualization.playback import ReplayClock
    from activebench.visualization.node import arguments
    import rclpy
    clock = ReplayClock(epoch, duration)
    clock.set_speed(args.speed)
    clock.seek(args.start)
    observer_args = arguments(['--episode', str(episode), '--mesh', str(mesh),
        '--mode', 'recorded-inspection', '--estimated', '--estimate-decoder',
        'raum.visualization:decode_current_pose', '--diagnostic-images',
        '--intrinsics', *map(str, intrinsics)])
    observer_args.mode = 'recorded-playback'
    node = controls = None
    viewers = []
    rclpy.init(args=[])
    try:
        with tempfile.TemporaryDirectory(prefix='raum-playback-layout-') as directory:
            node = observer_class()(observer_args, clock)
            controls = PlaybackControls(clock, node.ledger.frame_times, episode)
            if args.rviz:
                for filename in ('activebench.rviz', 'estimated_map.rviz'):
                    viewers.append(subprocess.Popen(['rviz2', '-d', str(replay_layout(filename, directory))]))
            print('OFFLINE REPLAY: %s | %.2fs | ROS domain %s' % (episode, duration, domain), flush=True)
            if args.autoplay:
                clock.play()
            while controls.running and rclpy.ok():
                clock.update()
                controls.refresh()
                controls.root.update()
                if controls.running:
                    rclpy.spin_once(node, timeout_sec=.01)
    except KeyboardInterrupt:
        pass
    finally:
        if controls is not None and controls.running:
            controls.close()
        if node is not None:
            node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()
        for viewer in viewers:
            if viewer.poll() is None:
                viewer.terminate()
        for viewer in viewers:
            try:
                viewer.wait(timeout=3.)
            except subprocess.TimeoutExpired:
                viewer.kill()
                viewer.wait(timeout=1.)


if __name__ == '__main__':
    main()
