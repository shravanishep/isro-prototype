"""Embedding entry points shared by indexing, evaluation, and uploaded imagery."""

from __future__ import annotations

from functools import lru_cache
from pathlib import Path

import numpy as np
import torch

from src.config import ARTIFACTS, DATA_PROCESSED
from src.models import MultiModalContrastiveCNN, ResNet18Baseline


@lru_cache(maxsize=2)
def get_model(model_name: str = "baseline"):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if model_name == "baseline":
        model = ResNet18Baseline(pretrained=True)
    elif model_name == "contrastive":
        model = MultiModalContrastiveCNN()
        checkpoint = ARTIFACTS / "models" / "contrastive_cnn.pt"
        if not checkpoint.exists():
            raise FileNotFoundError(f"Trained checkpoint not found: {checkpoint}")
        model.load_state_dict(torch.load(checkpoint, map_location=device, weights_only=False)["model"])
    else:
        raise ValueError("model_name must be baseline or contrastive")
    return model.to(device).eval(), device


def embed_array(array: np.ndarray, modality: str = "optical", model_name: str = "baseline") -> np.ndarray:
    """Embed a CHW preprocessed array into a normalized 512-D or 128-D vector."""
    model, device = get_model(model_name)
    tensor = torch.as_tensor(np.asarray(array, dtype=np.float32)[None]).to(device)
    with torch.no_grad():
        if model_name == "contrastive":
            output = model(tensor, modality)
        else:
            if modality == "sar":
                if tensor.shape[1] != 2:
                    raise ValueError("Baseline SAR input must contain VV and VH channels")
                tensor = torch.stack([tensor[:, 1], tensor[:, 0], tensor.mean(dim=1)], dim=1)
            elif modality == "multispectral":
                tensor = tensor[:, [2, 1, 0]]
            elif modality != "optical" or tensor.shape[1] != 3:
                raise ValueError("Baseline optical input must have three channels")
            low, high = tensor.amin(dim=(2, 3), keepdim=True), tensor.amax(dim=(2, 3), keepdim=True)
            tensor = (tensor - low) / (high - low + 1e-6)
            mean = torch.tensor([.485, .456, .406], device=device).view(1, 3, 1, 1)
            std = torch.tensor([.229, .224, .225], device=device).view(1, 3, 1, 1)
            output = model((tensor - mean) / std)
    return output[0].cpu().numpy().astype(np.float32)


def embed_geotiff(filepath: str | Path, modality: str, model_name: str = "baseline") -> np.ndarray:
    """Read compatible multi-band GeoTIFF data and apply modality preprocessing."""
    import rasterio

    from src.preprocess import (
        preprocess_multispectral,
        preprocess_optical,
        preprocess_sar,
    )

    with rasterio.open(filepath) as dataset:
        raw = dataset.read().transpose(1, 2, 0)
    stats = {}
    if model_name == "contrastive":
        stats_path = DATA_PROCESSED / "normalization_stats.json"
        if stats_path.exists():
            import json

            stats = json.loads(stats_path.read_text(encoding="utf-8")).get(modality, {})
    if modality == "sar":
        if raw.shape[-1] < 8:
            raise ValueError("SAR GeoTIFF needs all eight So2Sat channel positions")
        array = preprocess_sar(raw, **stats)
    elif modality == "optical":
        if raw.shape[-1] < 10:
            raise ValueError("Optical GeoTIFF needs the ten Sentinel-2 bands")
        array = preprocess_optical(raw, **stats)
    elif modality == "multispectral":
        if raw.shape[-1] < 10:
            raise ValueError("Multispectral GeoTIFF needs ten Sentinel-2 bands")
        array = preprocess_multispectral(raw, **stats)
    else:
        raise ValueError(f"Unsupported modality: {modality}")
    return embed_array(array, modality, model_name)
