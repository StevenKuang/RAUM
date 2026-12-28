"""Read and validate recordings without importing PyTorch or SLAM extensions."""
import math
from pathlib import Path
import statistics
from streaming.rgb_sampling import RGBSampler, timestamp_ns


def inspect_dataset(images, imu_file, calib_file, rgb_ns=True, imu_ns=True, imu_offset=0.0,
                    max_rgb_fps=0.0):
    images = Path(images)
    sampler = RGBSampler(max_rgb_fps)
    paths = sorted((p for p in images.iterdir() if p.suffix.lower() in ('.jpg', '.jpeg', '.png')),
                   key=lambda p: timestamp_ns(p.stem, rgb_ns))
    if not paths:
        raise ValueError('No timestamp-named RGB images found')
    rgb_t_ns = [timestamp_ns(p.stem, rgb_ns) for p in paths]
    selected = [sampler.select(t) for t in rgb_t_ns]
    rgb_t = [t/1e9 for t in rgb_t_ns]
    rows = []
    for line in Path(imu_file).read_text().splitlines():
        line = line.strip()
        if not line or line.startswith('#'):
            continue
        row = tuple(map(float, line.replace(',', ' ').split()))
        if len(row) != 7 or not all(map(math.isfinite, row)):
            raise ValueError('IMU rows must contain 7 finite values')
        rows.append((row[0]/(1e9 if imu_ns else 1)+imu_offset, *row[1:]))
    if len(rows) < 2:
        raise ValueError('At least two IMU samples are required')
    imu_t = [r[0] for r in rows]
    if any(b <= a for a, b in zip(imu_t, imu_t[1:])):
        raise ValueError('IMU timestamps must strictly increase')
    calib = tuple(map(float, Path(calib_file).read_text().split()))
    if len(calib) < 4 or not all(map(math.isfinite, calib)) or min(calib[:2]) <= 0:
        raise ValueError('Invalid camera calibration')
    usable = [(p, t) for p, t in zip(paths, rgb_t) if imu_t[0] <= t <= imu_t[-1]]
    if len(usable) < 2:
        raise ValueError('RGB and IMU clocks do not have a usable overlap')
    summary = {
        'images': len(paths), 'imu_samples': len(rows), 'usable_images': len(usable),
        'images_outside_imu_interval': len(paths)-len(usable),
        'rgb_duration_s': rgb_t[-1]-rgb_t[0], 'imu_duration_s': imu_t[-1]-imu_t[0],
        'median_imu_hz': 1/statistics.median(b-a for a, b in zip(imu_t, imu_t[1:])),
        'largest_imu_gap_s': max(b-a for a, b in zip(imu_t, imu_t[1:])),
        'median_accel_norm': statistics.median(math.sqrt(sum(v*v for v in r[4:])) for r in rows),
        'calibration': calib,
    }
    selected_usable, sources = [], []
    usable_index = 0
    selected_outside = 0
    for raw_index, (path, stamp_ns, stamp, keep) in enumerate(zip(paths, rgb_t_ns, rgb_t, selected)):
        if imu_t[0] <= stamp <= imu_t[-1]:
            if keep:
                selected_usable.append((path, stamp))
                sources.append(dict(source_path=str(path), source_timestamp_ns=stamp_ns,
                                    raw_source_index=raw_index, usable_source_index=usable_index))
            usable_index += 1
        elif keep:
            selected_outside += 1
    summary['rgb_sampling'] = dict(sampler.summary(),
        selected_usable_images=len(selected_usable),
        selected_images_outside_imu_interval=selected_outside,
        timestamp_conversion='integer_ns' if rgb_ns else 'decimal_seconds_to_ns_round_half_even')
    summary['selected_frame_sources'] = sources
    return selected_usable, rows, calib, summary
