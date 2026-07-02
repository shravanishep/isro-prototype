"""Search utilities for the satellite retrieval prototype.

This module loads FAISS indexes and metadata, performs cross-modal retrieval,
and formats a short explanation for the top match.
"""

import json
import os

import faiss
import numpy as np

from src.config import (
	EMBED_DIM,
	OPTICAL_DIR,
	OPTICAL_INDEX_PATH,
	OPTICAL_META_PATH,
	SAR_INDEX_PATH,
	SAR_META_PATH,
)
from src.embed import embed_optical_file


def load_index_and_meta(index_path: str, meta_path: str):
	"""Load a FAISS index and its metadata list."""

	if not os.path.exists(index_path) or not os.path.exists(meta_path):
		raise FileNotFoundError("Run build_index.py first")

	index = faiss.read_index(index_path)
	with open(meta_path, "r", encoding="utf-8") as handle:
		metadata = json.load(handle)

	return index, metadata


def search(query_embedding: np.ndarray, target_modality: str, top_k: int = 5) -> list[dict]:
	"""Search the requested modality index with a query embedding."""

	if target_modality == "optical":
		index_path = OPTICAL_INDEX_PATH
		meta_path = OPTICAL_META_PATH
	elif target_modality == "sar":
		index_path = SAR_INDEX_PATH
		meta_path = SAR_META_PATH
	else:
		raise ValueError("target_modality must be 'optical' or 'sar'")

	index, metadata = load_index_and_meta(index_path, meta_path)

	query = np.asarray(query_embedding, dtype=np.float32).reshape(1, EMBED_DIM)
	similarities, indices = index.search(query, top_k)

	results = []
	for similarity, index_position in zip(similarities[0], indices[0]):
		if index_position < 0 or index_position >= len(metadata):
			continue
		result = dict(metadata[index_position])
		result["similarity"] = round(float(similarity), 4)
		results.append(result)

	results.sort(key=lambda item: item["similarity"], reverse=True)
	return results


def generate_explanation(query_modality: str, target_modality: str, top_result: dict) -> str:
	"""Generate a short human-readable explanation for the top retrieval result."""

	tile_name = top_result.get("tile_name", "unknown_tile")
	similarity = top_result.get("similarity", 0.0)
	return (
		f"This {query_modality} tile shows strong feature alignment with {target_modality} tile "
		f"'{tile_name}' (similarity: {similarity}), suggesting shared land-cover / surface "
		f"characteristics consistent with the CROMA cross-modal embedding space."
	)


def _first_file_in(directory: str) -> str:
	"""Return the first file found in a directory."""

	for name in sorted(os.listdir(directory)):
		path = os.path.join(directory, name)
		if os.path.isfile(path):
			return path
	raise FileNotFoundError(f"No files found in {directory}")


if __name__ == "__main__":
	optical_file = _first_file_in(OPTICAL_DIR)
	query_embedding = embed_optical_file(optical_file)
	results = search(query_embedding, "sar", top_k=5)
	print(results)
	if results:
		print(generate_explanation("optical", "sar", results[0]))
