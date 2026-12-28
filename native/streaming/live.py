"""Thread-safe handoff from recorded wire events to RGB+IMU processing."""
from collections import deque
import threading

from streaming.phone import Camera, Frame
from streaming.rgb_sampling import RGBSampler


class LiveBuffer:
    def __init__(self, imu_offset=0.0, max_pending=2048, max_age_s=0.0, max_gap_s=0.5,
                 max_rgb_fps=0.0):
        if max_age_s < 0 or max_gap_s <= 0:
            raise ValueError('Require max_age_s >= 0 and max_gap_s > 0')
        self.condition = threading.Condition()
        self.camera = None
        self.frames = deque()
        self.imus = []
        self.done = False
        self.error = None
        self.imu_offset = imu_offset
        self.max_pending = max_pending
        self.outside_imu = 0
        self.peak_pending = 0
        self.max_age_s, self.max_gap_s = max_age_s, max_gap_s
        self.last_delivered_ns = None
        self.dropped_online = 0
        self.rgb_sampler = RGBSampler(max_rgb_fps)
        self.frame_source_indices = {}
        self.last_delivered_source_index = None
        self.backlog_rejected = 0

    def consume(self, event, rows):
        # Recorder has already persisted the image; queue metadata, not JPEGs.
        with self.condition:
            # Preserve every synchronized IMU row even when RGB is rejected.
            self.imus.extend((r[0]/1e9+self.imu_offset, *r[1:]) for r in rows)
            if isinstance(event, Camera):
                self.camera = event
            elif isinstance(event, Frame):
                if not self.rgb_sampler.select(event.t_ns):
                    self.condition.notify_all()
                    return
                if len(self.frames) >= self.max_pending:
                    self.backlog_rejected += 1
                    self.condition.notify_all()
                    raise RuntimeError('Live processing backlog is full; saved data can be reconstructed offline')
                self.frames.append((event.t_ns, event.width, event.height))
                self.frame_source_indices[event.t_ns] = self.rgb_sampler.raw_images - 1
                self.peak_pending = max(self.peak_pending, len(self.frames))
            self.condition.notify_all()

    def close(self, error=None):
        with self.condition:
            self.done, self.error = True, error
            self.condition.notify_all()

    def next_frame(self):
        """Wait for calibration and an IMU bracket; never extrapolate a frame."""
        with self.condition:
            while True:
                if self.error is not None:
                    raise RuntimeError('Phone receiver failed; inspect the saved session') from self.error
                if self.done and self.camera is None:
                    raise ValueError('Stream ended without camera calibration')
                if self.camera is not None and self.frames:
                    if self.max_age_s and self.last_delivered_ns is not None and len(self.imus) >= 2:
                        # Select only IMU-covered images. Keep every IMU sample;
                        # the estimator integrates across omitted RGB frames.
                        covered = [i for i, f in enumerate(self.frames)
                                   if self.imus[0][0] <= f[0]/1e9 <= self.imus[-1][0]]
                        if covered:
                            newest = self.frames[covered[-1]][0]
                            target = newest - self.max_age_s*1e9
                            limit = self.last_delivered_ns + self.max_gap_s*1e9
                            chosen = 0
                            for i in covered:
                                if self.frames[i][0] <= min(target, limit):
                                    chosen = i
                                else:
                                    break
                            for _ in range(chosen):
                                self.frame_source_indices.pop(self.frames.popleft()[0])
                                self.dropped_online += 1
                    t = self.frames[0][0]/1e9
                    if len(self.imus) >= 2 and self.imus[0][0] <= t <= self.imus[-1][0]:
                        frame = self.frames.popleft()
                        self.last_delivered_ns = frame[0]
                        self.last_delivered_source_index = self.frame_source_indices.pop(frame[0])
                        return frame
                    if (self.imus and t < self.imus[0][0]) or self.done:
                        self.frame_source_indices.pop(self.frames.popleft()[0])
                        self.outside_imu += 1
                        continue
                if self.done:
                    return None
                self.condition.wait(timeout=1)

    def snapshot(self):
        with self.condition:
            return list(self.imus)

    def sampling_status(self):
        with self.condition:
            return dict(rgb_sampling=self.rgb_sampler.summary(),
                        images_outside_imu_interval=self.outside_imu,
                        peak_pending_images=self.peak_pending,
                        pending_images=len(self.frames),
                        dropped_online_images=self.dropped_online,
                        backlog_rejected_images=self.backlog_rejected)
