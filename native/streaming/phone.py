"""Original PhoneStreamer wire format with one explicit IMU unit conversion.

Wire timestamps are integer nanoseconds on the phone's monotonic clock. Gyro
is rad/s and accelerometer is in g. Saved imu.csv uses ns, rad/s and -9.81*g,
matching Estimator's iPhone convention. Runtime snapshots use seconds and SI units.
"""
from collections import deque
from dataclasses import asdict, dataclass
import csv
import json
import math
from pathlib import Path
import socket
import struct
import time

MAX_PACKET = 32 * 1024 * 1024


class PacketBoundaryReset(ConnectionResetError):
    """Transport reset before any bytes of a new packet header were received."""


@dataclass(frozen=True)
class Camera:
    width: int
    height: int
    fx: float
    fy: float
    cx: float
    cy: float
    lens_position: float


@dataclass(frozen=True)
class Frame:
    t_ns: int
    width: int
    height: int
    jpeg: bytes


@dataclass(frozen=True)
class IMU:
    t_ns: int
    sensor: int  # 0: accelerometer, 1: gyroscope
    xyz: tuple


def _read_exact(stream, size, boundary=False):
    chunks = bytearray()
    read = stream.recv if hasattr(stream, "recv") else stream.read
    while len(chunks) < size:
        try:
            piece = read(size - len(chunks))
        except ConnectionResetError as exc:
            if boundary and not chunks:
                raise PacketBoundaryReset(*exc.args) from exc
            raise
        if not piece:
            if boundary and not chunks:
                return None
            raise EOFError(f"Truncated packet: got {len(chunks)} of {size} bytes")
        chunks.extend(piece)
    return bytes(chunks)


def read_packet(stream):
    header = _read_exact(stream, 4, boundary=True)
    if header is None:
        return None
    size, = struct.unpack(">I", header)
    if not 1 <= size <= MAX_PACKET:
        raise ValueError(f"Invalid packet length: {size}")
    return _read_exact(stream, size)


def pack(body):
    return struct.pack(">I", len(body)) + body


def decode(body):
    kind, payload = body[0], body[1:]
    if kind == 1:
        if len(payload) < 20:
            raise ValueError("Truncated image metadata")
        t, w, h, size = struct.unpack(">QIII", payload[:20])
        if not (0 < w <= 16384 and 0 < h <= 16384 and size > 0):
            raise ValueError("Invalid image dimensions or JPEG length")
        if len(payload) != 20 + size:
            raise ValueError("JPEG length does not match packet length")
        return Frame(t, w, h, payload[20:])
    if kind == 2:
        if len(payload) != 33:
            raise ValueError("Invalid IMU packet length")
        t, sensor, x, y, z = struct.unpack(">QBddd", payload)
        if sensor not in (0, 1) or not all(map(math.isfinite, (x, y, z))):
            raise ValueError("Invalid IMU sensor or non-finite measurement")
        return IMU(t, sensor, (x, y, z))
    if kind == 3:
        if len(payload) != 28:
            raise ValueError("Invalid camera packet length")
        cam = Camera(*struct.unpack(">IIfffff", payload))
        if not (0 < cam.width <= 16384 and 0 < cam.height <= 16384):
            raise ValueError("Invalid camera dimensions")
        if not all(math.isfinite(v) for v in (cam.fx, cam.fy, cam.cx, cam.cy, cam.lens_position)):
            raise ValueError("Non-finite camera calibration")
        if cam.fx <= 0 or cam.fy <= 0:
            raise ValueError("Non-positive camera focal length")
        return cam
    raise ValueError(f"Unknown packet type: {kind}")


class Synchronizer:
    """Interpolate gyro to accelerometer timestamps, preserving arrival lag.

    Samples must be monotonic within each sensor. Keep two seconds of gyro
    history even when no accelerometer samples are pending, since the two iOS
    callbacks can arrive at different times. Never extrapolate an endpoint.
    """
    def __init__(self):
        self.accel, self.gyro = deque(), deque()
        self.last = [-1, -1]
        self.unbracketed = 0

    def add(self, sample):
        if sample.t_ns <= self.last[sample.sensor]:
            raise ValueError("Non-monotonic timestamp within IMU sensor stream")
        self.last[sample.sensor] = sample.t_ns
        target = self.accel if sample.sensor == 0 else self.gyro
        target.append((sample.t_ns, *sample.xyz))
        rows = []
        while self.accel and len(self.gyro) >= 2:
            t, *accel = self.accel[0]
            if t > self.gyro[-1][0]:
                break
            if t < self.gyro[0][0]:
                self.accel.popleft()
                self.unbracketed += 1
                continue
            # Do not prune here: a delayed accel callback may still need history.
            for left, right in zip(self.gyro, list(self.gyro)[1:]):
                if left[0] <= t <= right[0]:
                    alpha = (t - left[0]) / (right[0] - left[0])
                    gyro = [a + alpha * (b - a) for a, b in zip(left[1:], right[1:])]
                    rows.append((t, *gyro, *(-9.81 * a for a in accel)))
                    self.accel.popleft()
                    break
        if self.gyro:
            cutoff = self.gyro[-1][0] - 2_000_000_000
            if self.accel:
                cutoff = min(cutoff, self.accel[0][0])
            while len(self.gyro) > 2 and self.gyro[1][0] < cutoff:
                self.gyro.popleft()
        if len(self.accel) > 2000 or len(self.gyro) > 4000:
            raise ValueError("IMU streams cannot be synchronized; excessive pending samples")
        return rows


class Recorder:
    def __init__(self, directory):
        self.directory = Path(directory)
        self.directory.mkdir(parents=True, exist_ok=False)
        (self.directory / "images").mkdir()
        self.files = []
        self.packet_file = self._open("packets.bin", "wb")
        self.imu_file = self._open("imu.csv", "w")
        self.accel_file = self._open("accel_raw.csv", "w")
        self.gyro_file = self._open("gyro_raw.csv", "w")
        self.imu_writer = csv.writer(self.imu_file)
        self.accel_writer = csv.writer(self.accel_file)
        self.gyro_writer = csv.writer(self.gyro_file)
        self.imu_writer.writerow(["# t_ns", "gx", "gy", "gz", "ax", "ay", "az"])
        self.accel_writer.writerow(["# t_ns", "ax_g", "ay_g", "az_g"])
        self.gyro_writer.writerow(["# t_ns", "gx_rad_s", "gy_rad_s", "gz_rad_s"])
        self.camera = None
        self.sync = Synchronizer()
        self.last_image = -1
        self.counts = dict(images=0, accel=0, gyro=0, synced_imu=0, packets=0)
        self.closed = False

    def _open(self, name, mode):
        f = (self.directory / name).open(mode)
        self.files.append(f)
        return f

    def consume(self, body):
        event = decode(body)
        self.packet_file.write(pack(body))
        self.counts["packets"] += 1
        rows = []
        if isinstance(event, Camera):
            if self.camera is not None and event != self.camera:
                raise ValueError("Camera calibration changed during recording; start a new session")
            self.camera = event
            (self.directory / "camera.json").write_text(json.dumps(asdict(event), indent=2) + "\n")
            (self.directory / "calib.txt").write_text(f"{event.fx} {event.fy} {event.cx} {event.cy}\n")
        elif isinstance(event, Frame):
            if event.t_ns <= self.last_image:
                raise ValueError("Non-monotonic image timestamps")
            if self.camera and (event.width, event.height) != (self.camera.width, self.camera.height):
                raise ValueError("Image dimensions differ from camera calibration")
            self.last_image = event.t_ns
            (self.directory / "images" / f"{event.t_ns}.jpg").write_bytes(event.jpeg)
            self.counts["images"] += 1
        else:
            writer = self.accel_writer if event.sensor == 0 else self.gyro_writer
            writer.writerow((event.t_ns, *event.xyz))
            self.counts["accel" if event.sensor == 0 else "gyro"] += 1
            rows = self.sync.add(event)
            self.imu_writer.writerows(rows)
            self.counts["synced_imu"] += len(rows)
        for f in self.files:
            f.flush()
        return event, rows

    def close(self, reason="eof"):
        if self.closed:
            return
        self.closed = True
        for f in self.files:
            f.close()
        summary = dict(self.counts, end_reason=reason,
                       pending_accel=len(self.sync.accel),
                       unbracketed_accel=self.sync.unbracketed,
                       imu_columns="t_ns,gx_rad_s,gy_rad_s,gz_rad_s,ax_m_s2,ay_m_s2,az_m_s2",
                       accel_conversion="-9.81 * raw_g (Estimator iPhone convention)",
                       clock="PhoneStreamer monotonic nanoseconds")
        (self.directory / "session.json").write_text(json.dumps(summary, indent=2) + "\n")


def receive(conn, recorder, on_event=None):
    reason = "eof"
    try:
        while (body := read_packet(conn)) is not None:
            event, rows = recorder.consume(body)
            if on_event:
                on_event(event, rows)
    except BaseException as exc:
        reason = f"{type(exc).__name__}: {exc}"
        raise
    finally:
        recorder.close(reason)


def replay(path, host, port, speed=1.0):
    """Replay an unmodified wire recording; speed=0 sends without timing waits."""
    first_t = None
    wall_start = time.monotonic()
    with socket.create_connection((host, port), timeout=15) as conn, Path(path).open("rb") as f:
        conn.settimeout(None)
        while (body := read_packet(f)) is not None:
            event = decode(body)
            if hasattr(event, "t_ns") and speed > 0:
                first_t = event.t_ns if first_t is None else first_t
                delay = (event.t_ns - first_t) / 1e9 / speed - (time.monotonic() - wall_start)
                if delay > 0:
                    time.sleep(delay)
            conn.sendall(pack(body))
