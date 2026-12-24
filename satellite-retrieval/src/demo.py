"""Small, tracked synthetic gallery used by lightweight Streamlit deployments."""

from __future__ import annotations

import json
from pathlib import Path

import faiss
import numpy as np

from src.config import ROOT
from src.search import search

DEMO_DATA = ROOT / "data"
DEMO_INDEX = DEMO_DATA / "index"
DEMO_MODALITIES = ("optical", "sar")


def demo_gallery_available() -> bool:
    """Return whether both prebuilt demo indexes and their metadata exist."""
    return all(
        (DEMO_INDEX / f"{modality}{suffix}").is_file()
        for modality in DEMO_MODALITIES
        for suffix in (".faiss", "_meta.json")
    )


def load_demo_gallery(modality: str):
    """Load a legacy demo index and adapt its metadata to the current search API."""
    if modality not in DEMO_MODALITIES:
        raise ValueError(f"Demo gallery does not include {modality!r}")

    index_path = DEMO_INDEX / f"{modality}.faiss"
    metadata_path = DEMO_INDEX / f"{modality}_meta.json"
    if not index_path.is_file() or not metadata_path.is_file():
        raise FileNotFoundError(f"The {modality} demo gallery is not available")

    index = faiss.read_index(str(index_path))
    raw_metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
    if index.ntotal != len(raw_metadata):
        raise ValueError(f"The {modality} demo index and metadata counts differ")

    metadata = []
    tile_suffix = "opt" if modality == "optical" else "sar"
    for item in raw_metadata:
        tile_name = item["tile_name"]
        sample_id = tile_name.removesuffix(f"_{tile_suffix}")
        class_name = sample_id.split("_")[0].replace("-", " ").title()
        relative_path = item["filepath"].replace("\\", "/")
        metadata.append(
            {
                "sample_id": sample_id,
                "sample_index": int(item["id"]),
                "label": class_name,
                "class_name": class_name,
                "modality": modality,
                "model_version": "baseline",
                "source": str(ROOT / Path(relative_path)),
                "tile_name": tile_name,
            }
        )
    return index, metadata


def search_demo(query_modality: str, query_position: int, target_modality: str, top_k: int = 5):
    """Search the tracked demo gallery using a precomputed ResNet embedding."""
    query_index, query_metadata = load_demo_gallery(query_modality)
    target_index, target_metadata = load_demo_gallery(target_modality)
    if query_position < 0 or query_position >= len(query_metadata):
        raise IndexError("Selected demo sample is outside the query gallery")

    query_vector = query_index.reconstruct(query_position)
    exclude_id = query_metadata[query_position]["sample_id"] if query_modality == target_modality else None
    return search(target_index, target_metadata, query_vector, top_k, exclude_id)


def read_demo_image(filepath: str, modality: str) -> np.ndarray:
    """Read a tracked synthetic GeoTIFF and return an RGB preview."""
    import rasterio

    with rasterio.open(filepath) as dataset:
        data = dataset.read().astype(np.float32)

    if modality == "optical":
        channels = data[[3, 2, 1]] if data.shape[0] >= 4 else data[:3]
    elif modality == "sar":
        vv = data[0]
        vh = data[1] if data.shape[0] > 1 else vv
        channels = np.stack((vv, vh, np.abs(vv - vh)))
    else:
        raise ValueError(f"Unsupported demo modality: {modality}")

    previews = []
    for channel in channels:
        low, high = np.nanmin(channel), np.nanmax(channel)
        scaled = (channel - low) / max(float(high - low), 1e-8)
        previews.append((np.nan_to_num(scaled) * 255).clip(0, 255).astype(np.uint8))
    return np.stack(previews, axis=-1)
