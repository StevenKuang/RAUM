"""Frozen MoGe priors and the depth contract shared with Estimator.

RGB is [1, 3, H, W] in [0, 1]. Depth is camera Z in metres, not ray length.
Invalid depths and normals are zero. Normals use OpenCV camera axes and face
the camera, matching Gaussian mapping's cross(down, right) depth normals.
"""
import hashlib
import importlib
import io
from pathlib import Path
import subprocess
import sys
import time

import torch
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parents[1]
MOGE_SOURCE_COMMIT = "74fbce054ebed49800de42d0ad0e83495065719a"
MOGE_MODELS = {
    "moge2": ("Ruicheng/moge-2-vitl-normal", "cb0e8bbd6b1e243589717c78e750b1ba4c093acf"),
    "moge3": ("Ruicheng/moge-3-vitl", "184008f877d7ad1ad4c2cd2182a9bd1f63d0e5be"),
}
MOGE_SHA256 = {
    "moge2": "280741fd09bc3f403ccff9967784c2a391b52d2c0742ae3efdb21d9f90cc1a01",
    "moge3": "9b41b7b9f65ad80aab7ad686f5e9cc0d1fd33f1964022618dfbcd52fc1fb7925",
}


def load_verified_checkpoint(path, expected_sha256):
    """Deserialize exactly the checked bytes, without a second storage read."""
    payload = Path(path).read_bytes()
    actual = hashlib.sha256(payload).hexdigest()
    if actual != expected_sha256:
        raise RuntimeError(f"MoGe checkpoint integrity failed: {path}; expected {expected_sha256}, "
                           f"got {actual}. Re-download and verify before inference.")
    return torch.load(io.BytesIO(payload), map_location="cpu", weights_only=True)


def inverse_depth_prior(depth):
    """Zero means absent evidence, including inf/NaN/nonpositive predictions."""
    valid = torch.isfinite(depth) & (depth > 0)
    safe = torch.where(valid, depth, torch.ones_like(depth))
    inverse = safe.reciprocal()
    return torch.where(valid & torch.isfinite(inverse), inverse, 0)


def prior_scale(disparity, prior):
    """Initialize the existing multiplicative inverse-depth alignment safely.

    Compare medians on the same valid support. With an entirely absent prior,
    leave its scale at one; JDSA excludes the zero prior from its residuals.
    """
    valid = torch.isfinite(prior) & (prior > 0) & torch.isfinite(disparity) & (disparity > 0)
    if not valid.any():
        return disparity.new_tensor(1.)
    scale = disparity[valid].median() / prior[valid].median()
    return torch.where(torch.isfinite(scale) & (scale > 0), scale, 1.)


def horizontal_fov(intrinsics, width):
    """MoGe accepts centred horizontal FoV, not a full calibration matrix.

    Keep the original (possibly off-centre) K for SLAM and GS. Both fx and width
    here must refer to the full prepared image, before DROID's stride-8 scaling.
    """
    k = torch.as_tensor(intrinsics).reshape(-1)
    if k.numel() != 4 or not torch.isfinite(k).all() or (k[:2] <= 0).any() or width <= 0:
        raise ValueError("Expected finite pixel intrinsics [fx, fy, cx, cy] with positive focal lengths")
    return torch.rad2deg(2 * torch.atan(k.new_tensor(float(width)) / (2 * k[0])))


def sanitize_moge_output(output, image_size):
    """Convert one batched official prediction to Estimator's finite tensor contract."""
    h, w = image_size
    if not all(key in output for key in ("depth", "normal", "mask")):
        raise ValueError("MoGe checkpoint must produce depth, normal and mask")
    depth, normal, mask = (output[key] for key in ("depth", "normal", "mask"))
    if depth.shape != (1, h, w) or normal.shape != (1, h, w, 3) or mask.shape != (1, h, w):
        raise ValueError("Unexpected MoGe output shapes; expected batched input-resolution depth/normal/mask")
    depth, normal = depth[0].float(), normal[0].float()
    valid = mask[0].bool() & torch.isfinite(depth) & (depth > 0)
    normal_valid = valid & torch.isfinite(normal).all(-1) & (normal.norm(dim=-1) > 1e-6)
    normal = torch.where(normal_valid[..., None], normal, 0.)
    normal = F.normalize(normal, dim=-1).permute(2, 0, 1).contiguous()
    depth = torch.where(valid, depth, 0.).contiguous()
    return depth, normal


class MoGePrior:
    """One lazy, strictly loaded model shared by live and offline keyframe paths."""

    def __init__(self, version, config=None, device="cuda:0"):
        self.version = "moge2" if version == "moge" else version
        if self.version not in MOGE_MODELS:
            raise ValueError(f"Unsupported MoGe version: {version}")
        cfg = dict(config or {})
        unknown = cfg.keys() - {"checkpoint", "revision", "sha256", "num_tokens", "precision", "refine_steps"}
        if unknown:
            raise ValueError(f"Unknown MoGe options: {sorted(unknown)}")
        repo, revision = MOGE_MODELS[self.version]
        self.checkpoint = cfg.get("checkpoint", repo)
        # A custom checkpoint must not accidentally receive the default repo's revision.
        self.revision = cfg.get("revision", revision if self.checkpoint == repo else None)
        self.expected_sha256 = cfg.get("sha256", MOGE_SHA256[self.version]
                                       if (self.checkpoint, self.revision) == (repo, revision) else None)
        if not self.expected_sha256 or len(self.expected_sha256) != 64:
            raise ValueError("Pin MoGe.sha256 for a custom checkpoint/revision")
        if not Path(self.checkpoint).is_file() and self.revision is None:
            raise ValueError("Pin MoGe.revision for a custom Hugging Face checkpoint")
        self.num_tokens = cfg.get("num_tokens", 1600)
        self.refine_steps = cfg.get("refine_steps", 3 if self.version == "moge3" else 0)
        self.precision = cfg.get("precision", "bf16")
        if type(self.num_tokens) is not int or not 1200 <= self.num_tokens <= 3600:
            raise ValueError("MoGe.num_tokens must be an integer in [1200, 3600]")
        if type(self.refine_steps) is not int or self.refine_steps < 0:
            raise ValueError("MoGe.refine_steps must be a nonnegative integer")
        if self.version == "moge2" and self.refine_steps:
            raise ValueError("MoGe-2 has no sparse refiner; refine_steps must be zero")
        if self.precision not in ("bf16", "fp32"):
            raise ValueError("MoGe.precision must be bf16 or fp32")
        self.device = torch.device(device)
        self.model = None
        self.load_s = None
        self.checkpoint_sha256 = None
        self.calls = []

    def load(self):
        if self.model is not None:
            return
        start = time.perf_counter()
        source = ROOT / "thirdparty/MoGe"
        if not (source / "moge/model/v3.py").exists():
            raise RuntimeError("Restore the tracked native/thirdparty/MoGe source; install requirements-moge.txt in the selected environment")
        from source_provenance import verify_moge_source
        verify_moge_source(source, MOGE_SOURCE_COMMIT)
        sys.path.insert(0, str(source))
        module = importlib.import_module(f"moge.model.v{self.version[-1]}")
        if not Path(module.__file__).resolve().is_relative_to(source.resolve()):
            raise RuntimeError("A different MoGe package was imported; use the pinned vendored source")
        from huggingface_hub import hf_hub_download
        path = (str(Path(self.checkpoint).resolve()) if Path(self.checkpoint).is_file() else
                hf_hub_download(self.checkpoint, "model.pt", revision=self.revision))
        # Load the exact bytes whose digest was checked. A separate hash/read
        # pair can miss inconsistent storage reads; this happened on this host.
        checkpoint = load_verified_checkpoint(path, self.expected_sha256)
        self.checkpoint_sha256 = self.expected_sha256
        model_config = checkpoint["model_config"]
        if self.version == "moge3" and not model_config.get("refiner"):
            raise ValueError("MoGe-3 requires a trained v3 refiner checkpoint")
        if self.version == "moge2" and model_config.get("refiner"):
            raise ValueError("Use mono_model: moge3 for a checkpoint containing a refiner")
        model = module.MoGeModel(**model_config)
        # Upstream permits partial weights. Here a missing head/refiner must fail.
        model.load_state_dict(checkpoint["model"], strict=True)
        for head in ("points_head", "normal_head", "mask_head", "scale_head"):
            if not hasattr(model, head):
                raise ValueError(f"Checkpoint is missing the required {head}")
        del checkpoint
        self.model = model.eval().requires_grad_(False).to(self.device)
        if self.precision == "bf16":
            if self.device.type != "cuda" or not torch.cuda.is_bf16_supported():
                raise ValueError("bf16 MoGe requires a supported CUDA device; select fp32 otherwise")
            self.model.enable_mixed_precision(torch.bfloat16)
            if hasattr(self.model, "refiner"):
                self.model.refiner.enable_mixed_precision(torch.bfloat16)
        if self.device.type == "cuda":
            torch.cuda.synchronize(self.device)
        self.load_s = time.perf_counter() - start

    @torch.no_grad()
    def __call__(self, rgb, intrinsics):
        if rgb.ndim != 4 or rgb.shape[:2] != (1, 3) or not rgb.is_floating_point():
            raise ValueError("MoGe expects floating RGB [1, 3, H, W] in [0, 1]")
        if not torch.isfinite(rgb).all() or rgb.min() < 0 or rgb.max() > 1:
            raise ValueError("MoGe expects raw RGB in [0, 1], before ImageNet normalization")
        fov = horizontal_fov(intrinsics, rgb.shape[-1]).to(self.device)
        self.load()
        if self.device.type == "cuda":
            torch.cuda.synchronize(self.device)
        start = time.perf_counter()
        # MotionFilter uses fp16 autocast for DROID; it must not leak into the
        # depth decoder or MoGe-3's fp32 voxelization/reprojection operations.
        with torch.autocast(self.device.type, enabled=False):
            kwargs = dict(num_tokens=self.num_tokens, fov_x=fov, use_fp16=False,
                          apply_mask=True, force_projection=True)
            if self.version == "moge3":
                kwargs["refine_steps"] = self.refine_steps
            output = self.model.infer(rgb.to(self.device, dtype=torch.float32), **kwargs)
            depth, normal = sanitize_moge_output(output, rgb.shape[-2:])
        if self.device.type == "cuda":
            torch.cuda.synchronize(self.device)
        elapsed = time.perf_counter() - start
        valid = depth > 0
        values = depth[valid]
        self.calls.append({"inference_s": elapsed, "fov_x_deg": float(fov),
                           "valid_fraction": float(valid.float().mean()),
                           "depth_median_m": float(values.median()) if values.numel() else None})
        return depth, normal

    def report(self):
        return {"provider": self.version, "checkpoint": self.checkpoint, "revision": self.revision,
                "checkpoint_sha256": self.checkpoint_sha256, "source_commit": MOGE_SOURCE_COMMIT,
                "source_root": str((ROOT / "thirdparty/MoGe").resolve()),
                "source_manifest_sha256": __import__("source_provenance").MOGE_MANIFEST_SHA256,
                "num_tokens": self.num_tokens, "precision": self.precision, "refine_steps": self.refine_steps,
                "load_s": self.load_s, "calls": self.calls,
                "depth_units": "metres before Estimator inverse-depth scale alignment",
                "mask_semantics": "geometry validity, not static-scene probability",
                "intrinsics_policy": "known horizontal FoV; original calibrated K retained by SLAM/GS"}
