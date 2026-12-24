"""Version-checked FAISS cosine retrieval helpers."""

from __future__ import annotations

import json

import faiss
import numpy as np

from src.config import INDEX_DIR


def load_index(model_name: str, modality: str):
    index_path = INDEX_DIR / f"{model_name}_{modality}.faiss"
    meta_path = INDEX_DIR / f"{model_name}_{modality}.json"
    if not index_path.exists() or not meta_path.exists():
        raise FileNotFoundError(f"Index is missing: {index_path}. Run python -m src.build_index.")
    index = faiss.read_index(str(index_path))
    metadata = json.loads(meta_path.read_text(encoding="utf-8"))
    if index.ntotal != len(metadata):
        raise ValueError("FAISS vector count and metadata count differ")
    if any(item.get("modality") != modality or item.get("model_version") != model_name for item in metadata):
        raise ValueError("Index metadata version or modality mismatch")
    return index, metadata


def search(index, metadata, query_embedding: np.ndarray, top_k: int = 5, exclude_id: str | None = None):
    if top_k not in (5, 10):
        raise ValueError("top_k must be 5 or 10")
    vector = np.asarray(query_embedding, dtype=np.float32).reshape(1, -1)
    if vector.shape[1] != index.d:
        raise ValueError(f"Embedding dimension mismatch: query={vector.shape[1]}, index={index.d}")
    norm = float(np.linalg.norm(vector))
    if norm <= 1e-12 or not np.isfinite(vector).all():
        raise ValueError("Query embedding must be finite and non-zero")
    vector /= norm
    scores, positions = index.search(vector, min(index.ntotal, top_k + (exclude_id is not None)))
    results = []
    seen = set()
    for score, position in zip(scores[0], positions[0]):
        if position < 0 or position >= len(metadata):
            continue
        item = metadata[int(position)]
        if item["sample_id"] == exclude_id or item["sample_id"] in seen:
            continue
        seen.add(item["sample_id"])
        results.append({**item, "similarity": float(score)})
        if len(results) == top_k:
            break
    return results

