"""EEGPT frozen representation for local, caller-supplied trial windows."""
from dataclasses import dataclass
from functools import partial
from hashlib import sha256
from importlib.util import module_from_spec, spec_from_file_location

import numpy as np
from scipy import linalg, signal


CHECKPOINT_SHA256 = "fb34c20609983324679b9534f9d17a2289a232d0276dd2b8b7d5b088f876f621"
ENCODER_SHA256 = "0371411f4c2bfc0d1d0999432c8cea82e1d0f76d2e89ac95089adfeb59ed2233"
EXCLUDED_CHANNELS = frozenset(("AF7", "AF8", "PO5", "PO6"))


def verify(path, expected):
    digest = sha256()
    with open(path, "rb") as file:
        for block in iter(lambda: file.read(1024 * 1024), b""):
            digest.update(block)
    if digest.hexdigest() != expected:
        raise ValueError(f"SHA-256 mismatch for {path}")


class Encoder:
    """Load the study encoder with locally supplied, hash-verified dependencies."""

    def __init__(self, channels, seconds, *, encoder_file, checkpoint_file):
        import torch
        from safetensors.torch import load_file

        if seconds not in (1, 4) or len(channels) != 43:
            raise ValueError("Expected the registered 43-channel, one- or four-second input")
        verify(encoder_file, ENCODER_SHA256)
        verify(checkpoint_file, CHECKPOINT_SHA256)
        spec = spec_from_file_location("eegpt_study_encoder", encoder_file)
        upstream = module_from_spec(spec)
        spec.loader.exec_module(upstream)
        self.net = upstream.EEGTransformer(
            img_size=(43, seconds * 256), patch_size=64, embed_dim=512,
            embed_num=4, depth=8, num_heads=8, mlp_ratio=4., qkv_bias=True,
            norm_layer=partial(torch.nn.LayerNorm, eps=1e-6),
        )
        prefix = "target_encoder."
        weights = {key[len(prefix):]: value
                   for key, value in load_file(str(checkpoint_file)).items()
                   if key.startswith(prefix)}
        self.net.load_state_dict(weights, strict=True)
        self.net.eval().requires_grad_(False)
        self.channel_ids = self.net.prepare_chan_ids(channels)
        self.patches = seconds * 4

    def embed(self, wave, device="cpu"):
        import torch

        array = np.asarray(wave, dtype=np.float32)
        if array.ndim != 3 or array.shape[1:] != (43, self.patches * 64):
            raise ValueError("Unexpected EEGPT window shape")
        self.net.to(device)
        ids = self.channel_ids.to(device)
        output = []
        with torch.inference_mode():
            for start in range(0, len(array), 4):
                batch = torch.from_numpy(np.ascontiguousarray(array[start:start + 4])).to(device)
                tokens = self.net(batch, ids)
                if tokens.shape[1:] != (self.patches, 4, 512):
                    raise ValueError(f"Unexpected EEGPT summary shape: {tokens.shape}")
                output.append(tokens.mean(dim=1).flatten(1).cpu().numpy())
        embeddings = np.concatenate(output) if output else np.empty((0, 2048), dtype=np.float32)
        if not np.isfinite(embeddings).all():
            raise ValueError("Nonfinite EEGPT features")
        return embeddings


def prepare_uv(windows):
    """Prepare registered 1-kHz microvolt windows for inference at 256 Hz."""
    x = signal.resample_poly(windows, 32, 125, axis=-1, padtype="line")
    sos = signal.butter(4, 38, fs=256, btype="lowpass", output="sos")
    x = signal.sosfiltfilt(sos, x, axis=-1)
    x -= x.mean(axis=1, keepdims=True)
    if not np.isfinite(x).all():
        raise ValueError("Nonfinite EEGPT input")
    return np.ascontiguousarray(x / 1000., dtype=np.float32)


def bound(features):
    values = np.column_stack((features, np.ones(len(features))))
    return values / np.maximum(1., np.linalg.norm(values, axis=1, keepdims=True))


@dataclass(frozen=True)
class Basis:
    mean: np.ndarray
    scale: np.ndarray
    standardized_mean: np.ndarray
    directions: np.ndarray

    def encode(self, features):
        standard = (np.asarray(features, dtype=float) - self.mean) / self.scale
        residual = (standard - self.standardized_mean) @ self.directions.T
        return bound(standard), bound(residual)


def build_basis(development_features):
    """Fit task and offset transforms using the balanced development histories."""
    raw = np.asarray(development_features, dtype=np.float64)
    if raw.ndim != 2 or raw.shape[1] != 2048 or len(raw) < 9 or not np.isfinite(raw).all():
        raise ValueError("Expected finite 2048-dimensional EEGPT development features")
    mean = raw.mean(0)
    scale = np.maximum(raw.std(0), 1e-6)
    z = (raw - mean) / scale
    center = z.mean(0)
    _, _, vectors = linalg.svd(z - center, full_matrices=False, check_finite=False)
    return Basis(mean, scale, center, vectors[:8])
