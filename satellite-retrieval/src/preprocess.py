"""Dataset-specific preprocessing for So2Sat LCZ42 version 4."""

from __future__ import annotations

import numpy as np


def _finite_float(array: np.ndarray) -> np.ndarray:
    values = np.asarray(array, dtype=np.float32)
    return np.nan_to_num(values, nan=0.0, posinf=0.0, neginf=0.0)


def _standardize(chw: np.ndarray, mean=None, std=None) -> np.ndarray:
    if mean is None or std is None:
        mean = np.mean(chw, axis=(1, 2), keepdims=True)
        std = np.std(chw, axis=(1, 2), keepdims=True)
    mean = np.asarray(mean, dtype=np.float32).reshape(-1, 1, 1)
    std = np.maximum(np.asarray(std, dtype=np.float32).reshape(-1, 1, 1), 1e-6)
    return np.clip((chw - mean) / std, -8.0, 8.0).astype(np.float32)


def preprocess_multispectral(sen2, mean=None, std=None) -> np.ndarray:
    """Return all ten Sentinel-2 channels in CHW layout; source is /10000 reflectance."""
    chw = _finite_float(sen2).transpose(2, 0, 1)
    chw = np.clip(chw, 0.0, 2.8)
    return _standardize(chw, mean, std)


def preprocess_optical(sen2, mean=None, std=None) -> np.ndarray:
    """Extract RGB in B04, B03, B02 order (So2Sat channels 2, 1, 0)."""
    rgb = _finite_float(sen2)[..., [2, 1, 0]]
    rgb = np.clip(rgb, 0.0, 2.8).transpose(2, 0, 1)
    return _standardize(rgb, mean, std)


def preprocess_sar(sen1, mean=None, std=None) -> np.ndarray:
    """Use Lee-filtered VH and VV intensity (channels 5 and 6, 1-based)."""
    source = _finite_float(sen1)[..., [4, 5]]
    source = np.maximum(source, 0.0)
    caps = np.percentile(source, 99.5, axis=(0, 1), keepdims=True)
    compressed = np.log1p(np.minimum(source, caps) * 100.0)
    return _standardize(compressed.transpose(2, 0, 1), mean, std)


def display_rgb(sen2) -> np.ndarray:
    """Return display-ready RGB float data using robust visualization scaling."""
    rgb = np.clip(_finite_float(sen2)[..., [2, 1, 0]], 0.0, 2.8)
    return np.clip(rgb / 0.35, 0, 1).astype(np.float32)


def display_sar(sen1) -> np.ndarray:
    """Render filtered VV/VH intensity as false-color RGB."""
    pair = np.maximum(_finite_float(sen1)[..., [5, 4]], 0.0)
    hi = np.maximum(np.percentile(pair, 99.0), 1e-6)
    gray = np.clip(np.log1p(pair * 100) / np.log1p(hi * 100), 0, 1)
    return np.stack([gray[..., 0], gray[..., 1], (gray[..., 0] + gray[..., 1]) / 2], axis=-1)

