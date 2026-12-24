"""Small, real So2Sat test gallery used by Streamlit deployments."""

from __future__ import annotations

import json
from pathlib import Path

import faiss

from src.config import ROOT
from src.search import search

DEMO_DIR = ROOT / "data" / "demo"
DEMO_INDEX_DIR = DEMO_DIR / "indexes"
DEMO_MODELS = ("baseline", "contrastive")
DEMO_MODALITIES = ("optical", "sar", "multispectral")


def demo_gallery_available() -> bool:
    """Check that the sample manifest, HDF5 pair, and all indexes are packaged."""
    needed = [DEMO_DIR / "manifest.jsonl", DEMO_DIR / "so2sat_test_64.h5"]
    for model_name in DEMO_MODELS:
        for modality in DEMO_MODALITIES:
            stem = f"{model_name}_{modality}"
            needed.extend((DEMO_INDEX_DIR / f"{stem}.faiss", DEMO_INDEX_DIR / f"{stem}.json"))
    return all(path.is_file() for path in needed)


def load_demo_gallery(model_name: str, modality: str):
    """Load a compact versioned FAISS gallery and its portable metadata."""
    if model_name not in DEMO_MODELS or modality not in DEMO_MODALITIES:
        raise ValueError("Unknown demo model or modality")

    stem = f"{model_name}_{modality}"
    index_path = DEMO_INDEX_DIR / f"{stem}.faiss"
    metadata_path = DEMO_INDEX_DIR / f"{stem}.json"
    if not index_path.is_file() or not metadata_path.is_file():
        raise FileNotFoundError(f"The {model_name}/{modality} demo gallery is missing")

    index = faiss.read_index(str(index_path))
    metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
    if index.ntotal != len(metadata):
        raise ValueError(f"The {model_name}/{modality} demo index and metadata counts differ")
    if any(
        item.get("modality") != modality or item.get("model_version") != model_name
        for item in metadata
    ):
        raise ValueError(f"The {model_name}/{modality} demo metadata version is invalid")

    for item in metadata:
        source = Path(item["source"])
        if not source.is_absolute():
            item["source"] = str(ROOT / source)
    return index, metadata


def search_demo(
    model_name: str,
    query_modality: str,
    query_position: int,
    target_modality: str,
    top_k: int = 5,
):
    """Search the real So2Sat demo gallery with a precomputed sample embedding."""
    query_index, query_metadata = load_demo_gallery(model_name, query_modality)
    target_index, target_metadata = load_demo_gallery(model_name, target_modality)
    if query_position < 0 or query_position >= len(query_metadata):
        raise IndexError("Selected demo sample is outside the query gallery")

    query_vector = query_index.reconstruct(query_position)
    exclude_id = query_metadata[query_position]["sample_id"] if query_modality == target_modality else None
    return search(target_index, target_metadata, query_vector, top_k, exclude_id)
