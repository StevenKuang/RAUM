"""Standalone saved-Gaussian Spark PLY export; no estimation or GT alignment.

The low-level converter definitions below are exact extractions of the existing
platform converter. ``export_saved_gaussians`` adds validation, exclusive writes
and provenance without modifying canonical NPZ/native receipts. Loading a PLY
never establishes native qualification, deadline eligibility or catalog discovery.
"""
from __future__ import annotations

import argparse
import hashlib
import io
import json
from pathlib import Path
from typing import Optional, Tuple

import numpy as np

CONVERTER_SOURCE = {'path': 'src/activebench/web_export.py', 'sha256': '3ca7f5e1e48134e5de2a1fb86117470f504524dd31942d4e090930bde1c4427a', 'revision': 'cd55ee6cb44fbda3cb9f45bb96f96b643ded958a', 'nodes': ['SH_C0', '_PLY_PROPS', '_sh_rest_props', 'ply_from_gaussians', 'splats_npz_to_ply']}

SH_C0 = 0.28209479177387814

_PLY_PROPS = (
    "x", "y", "z", "nx", "ny", "nz",
    "f_dc_0", "f_dc_1", "f_dc_2", "opacity",
    "scale_0", "scale_1", "scale_2",
    "rot_0", "rot_1", "rot_2", "rot_3",
)

def _sh_rest_props(sh_degree: int) -> Tuple[str, ...]:
    """Standard 3DGS PLY property names for SH bands above DC.

    ``f_rest_{channel * K + coefficient}``: all R coefficients, then G, then B.
    Spark v2.1.0's rust/spark-lib/src/ply.rs ``f_rest_name`` uses this order;
    the in-memory gsplat array instead has shape (N, K, 3).
    """

    coeffs = (sh_degree + 1) ** 2 - 1
    return tuple("f_rest_%d" % k for k in range(coeffs * 3))

def ply_from_gaussians(
    centers: np.ndarray,
    scales: np.ndarray,
    quats_wxyz: np.ndarray,
    opacities: np.ndarray,
    colors: np.ndarray,
    sh_rest: Optional[np.ndarray] = None,
    sh_degree: int = 0,
    sh0: Optional[np.ndarray] = None,
) -> bytes:
    """Standard 3DGS binary PLY from raw gaussian arrays.

    Inverts the activations 3DGS readers apply: colors -> DC coefficients,
    linear scales -> log, opacities -> logits; clamps keep degenerate
    gaussians (scale 0, opacity 1) finite instead of propagating inf.

    When ``sh_rest`` is provided with ``sh_degree > 0``, appends the
    ``f_rest_*`` properties matching the standard 3DGS layout so Spark's
    LoD builder and other SH-aware renderers can evaluate view-dependent
    color. ``sh_rest`` must have shape ``(N, K, 3)`` where
    ``K = (sh_degree+1)**2 - 1``.
    """

    n = len(centers)
    opacities = np.clip(np.asarray(opacities, np.float64).reshape(-1), 1e-6, 1 - 1e-6)
    quats = np.asarray(quats_wxyz, np.float64)
    norms = np.linalg.norm(quats, axis=1, keepdims=True)
    if not np.all(np.isfinite(norms)) or np.any(norms <= 0):
        raise ValueError("Gaussian rotations must be finite nonzero quaternions")
    quats = quats / norms

    sh_rest_props: Tuple[str, ...] = ()
    sh_rest_flat: Optional[np.ndarray] = None
    if sh_degree > 0 and sh_rest is not None:
        coeffs = (sh_degree + 1) ** 2 - 1
        arr = np.asarray(sh_rest, np.float32)
        if arr.shape != (n, coeffs, 3):
            raise ValueError(
                "sh_rest must have shape (%d, %d, 3) for sh_degree=%d, got %s"
                % (n, coeffs, sh_degree, arr.shape)
            )
        sh_rest_flat = arr.transpose(0, 2, 1).reshape(n, coeffs * 3)
        sh_rest_props = _sh_rest_props(sh_degree)

    props = _PLY_PROPS + sh_rest_props
    out = np.empty((n, len(props)), dtype=np.float32)
    out[:, 0:3] = centers
    out[:, 3:6] = 0.0  # normals: unused by 3DGS, present for reader compat
    if sh0 is not None:
        dc = np.asarray(sh0, np.float32)
        if dc.shape not in ((n, 3), (n, 1, 3)):
            raise ValueError("sh0 must have shape (N, 3) or (N, 1, 3)")
        out[:, 6:9] = dc.reshape(n, 3)
    else:
        out[:, 6:9] = (np.asarray(colors, np.float64) - 0.5) / SH_C0
    out[:, 9] = np.log(opacities / (1.0 - opacities))
    out[:, 10:13] = np.log(np.clip(np.asarray(scales, np.float64), 1e-9, None))
    out[:, 13:17] = quats
    if sh_rest_flat is not None:
        out[:, 17:] = sh_rest_flat

    header = "\n".join(
        ["ply", "format binary_little_endian 1.0", "element vertex %d" % n]
        + ["property float %s" % p for p in props]
        + ["end_header", ""]
    )
    return header.encode("ascii") + out.tobytes()

def splats_npz_to_ply(
    npz_path: Path,
    ply_path: Path,
    sh_degree: Optional[int] = None,
) -> Tuple[int, int]:
    """Convert a saved ``gaussians.npz`` to a 3DGS PLY.

    Returns ``(gaussian_count, sh_degree_used)``. When the NPZ stores
    ``sh_rest`` (gsplat SH3 backends do), the PLY preserves the full SH3
    coefficients unless ``sh_degree`` is explicitly overridden. A SH0-only
    NPZ falls back to the legacy DC-only PLY so older artifacts stay
    readable without retraining.
    """

    with np.load(npz_path) as data:
        centers = data["centers"]
        scales = data["scales"]
        quats_wxyz = data["quats_wxyz"]
        opacities = data["opacities"]
        colors = data["colors"]
        sh_rest = data["sh_rest"] if "sh_rest" in data.files else None
        sh0 = data["sh0"] if "sh0" in data.files else None
        recorded_degree = int(data["sh_degree"]) if "sh_degree" in data.files else 0
        count = len(centers)
    if sh_degree is None:
        sh_degree = recorded_degree
        if sh_degree == 0 and sh_rest is not None:
            # NPZ predates the explicit sh_degree field but carries
            # coefficients — infer the degree from their count.
            sh_degree = int(np.sqrt(sh_rest.shape[1] + 1)) - 1
    payload = ply_from_gaussians(
        centers, scales, quats_wxyz, opacities, colors,
        sh_rest=sh_rest, sh_degree=sh_degree, sh0=sh0,
    )
    Path(ply_path).write_bytes(payload)
    return count, sh_degree


def _validated_arrays(source_bytes: bytes):
    """Validate saved values without interpreting native qualification receipts."""
    with np.load(io.BytesIO(source_bytes), allow_pickle=False) as data:
        required = ('centers', 'scales', 'quats_wxyz', 'opacities', 'colors')
        arrays = {name: data[name] for name in required}
        for name in ('sh0', 'sh_rest', 'sh_degree'):
            if name in data.files:
                arrays[name] = data[name]
    centers = arrays['centers']
    if centers.ndim != 2 or centers.shape[1:] != (3,) or len(centers) == 0:
        raise ValueError('centers must be nonempty Nx3')
    count = len(centers)
    for name, shape in [('centers', (count, 3)), ('scales', (count, 3)),
                        ('quats_wxyz', (count, 4)), ('colors', (count, 3))]:
        if arrays[name].shape != shape:
            raise ValueError(name + ' has invalid shape')
    if arrays['opacities'].shape not in ((count,), (count, 1)):
        raise ValueError('opacities must be N or Nx1')
    for name, value in arrays.items():
        if value.dtype.kind not in 'fiu' or not np.isfinite(value).all():
            raise ValueError(name + ' must contain finite real numeric values')
    if np.any(np.linalg.norm(arrays['quats_wxyz'].astype(np.float64), axis=1) <= 0):
        raise ValueError('quaternions must be nonzero')
    if 'sh0' in arrays and arrays['sh0'].shape not in ((count, 3), (count, 1, 3)):
        raise ValueError('sh0 has invalid shape')
    degree = 0
    if 'sh_degree' in arrays:
        value = arrays['sh_degree']
        if value.shape != () or float(value) != int(value) or int(value) < 0:
            raise ValueError('sh_degree must be a nonnegative integer scalar')
        degree = int(value)
    rest = arrays.get('sh_rest')
    if rest is not None:
        if rest.ndim != 3 or rest.shape[0] != count or rest.shape[2] != 3:
            raise ValueError('sh_rest must be NxKx3')
        if degree == 0:
            degree = int(np.sqrt(rest.shape[1] + 1)) - 1
        if rest.shape[1] != (degree + 1) ** 2 - 1:
            raise ValueError('sh_rest coefficient count does not match degree')
    elif degree > 0:
        raise ValueError('positive sh_degree requires sh_rest')
    return arrays, count, degree


def export_saved_gaussians(input_path, output_path, *, metadata_path=None):
    """Validate and exclusively write PLY plus an unqualified provenance sidecar.

    This optional offline format conversion does not train, optimize, align,
    register a model in Spark menus, or modify the input/export.json. Unknown
    gauge remains unknown. Existing output or sidecar paths are never replaced.
    """
    source = Path(input_path)
    output = Path(output_path)
    metadata = Path(metadata_path) if metadata_path is not None else output.with_suffix(output.suffix + '.json')
    if source.resolve() in (output.resolve(), metadata.resolve()) or output.resolve() == metadata.resolve():
        raise ValueError('input, output and metadata must be distinct paths')
    if output.exists() or metadata.exists():
        raise FileExistsError('output or metadata already exists')
    source_bytes = source.read_bytes()
    arrays, count, degree = _validated_arrays(source_bytes)
    payload = ply_from_gaussians(*(arrays[name] for name in
        ('centers', 'scales', 'quats_wxyz', 'opacities', 'colors')),
        sh_rest=arrays.get('sh_rest'), sh_degree=degree, sh0=arrays.get('sh0'))
    # Preserve low-level clipping semantics, but never publish nonfinite float32
    # values caused by overflow in an otherwise finite high-precision source.
    body = payload.split(b'end_header\n', 1)[1]
    if not np.isfinite(np.frombuffer(body, dtype=np.float32)).all():
        raise ValueError('converted PLY contains nonfinite float32 values')
    original = source.with_name('export.json')
    original_receipt = None
    original_receipt_hash = None
    if original.exists():
        receipt_bytes = original.read_bytes()
        original_receipt_hash = hashlib.sha256(receipt_bytes).hexdigest()
        original_receipt = json.loads(receipt_bytes)
    receipt = dict(schema='raum_saved_ply_conversion_v1',
        source_name=source.name, source_sha256=hashlib.sha256(source_bytes).hexdigest(),
        output_name=output.name, output_sha256=hashlib.sha256(payload).hexdigest(),
        gaussian_count=count, sh_degree=degree, converter_source=CONVERTER_SOURCE,
        transform='identity; no alignment or training', qualification='not_assessed',
        catalog_registration=False, original_export_json=original_receipt,
        original_export_json_sha256=original_receipt_hash)
    encoded = (json.dumps(receipt, indent=2, allow_nan=False) + '\n').encode()
    with output.open('xb') as handle:
        handle.write(payload)
    try:
        with metadata.open('xb') as handle:
            handle.write(encoded)
    except BaseException:
        output.unlink()
        raise
    return receipt


def main(argv=None):
    parser = argparse.ArgumentParser(description='Convert saved Gaussian NPZ to existing Spark-compatible PLY.')
    parser.add_argument('--input', required=True, type=Path)
    parser.add_argument('--output', required=True, type=Path)
    parser.add_argument('--metadata', type=Path, help='Optional sidecar path (default: OUTPUT.json).')
    args = parser.parse_args(argv)
    receipt = export_saved_gaussians(args.input, args.output, metadata_path=args.metadata)
    print(json.dumps(dict(gaussian_count=receipt['gaussian_count'], sh_degree=receipt['sh_degree'],
                          qualification=receipt['qualification'])))
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
