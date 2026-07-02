"""Index building utilities for the satellite retrieval prototype.

This module embeds optical and SAR tiles, builds FAISS inner-product indexes,
and stores metadata alongside each saved index.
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
	SAR_DIR,
	SAR_INDEX_PATH,
	SAR_META_PATH,
)
from src.embed import embed_optical_file, embed_sar_file


def build_index(source_dir: str, embed_fn, index_path: str, meta_path: str, modality: str):
	"""Build and persist a FAISS index plus metadata for a modality."""

	vectors = []
	metadata = []

	file_names = sorted(
		name
		for name in os.listdir(source_dir)
		if name.lower().endswith((".tif", ".tiff"))
	)

	running_index = 0
	for file_name in file_names:
		filepath = os.path.join(source_dir, file_name)
		try:
			vector = embed_fn(filepath)
			vectors.append(vector.astype(np.float32, copy=False))
			metadata.append(
				{
					"id": running_index,
					"filepath": filepath,
					"modality": modality,
					"tile_name": os.path.splitext(file_name)[0],
				}
			)
			running_index += 1
		except Exception as exc:
			print(f"Warning: skipping {filepath} due to error: {exc}")

	if vectors:
		matrix = np.stack(vectors, axis=0).astype(np.float32)
	else:
		matrix = np.empty((0, EMBED_DIM), dtype=np.float32)

	index = faiss.IndexFlatIP(EMBED_DIM)
	if matrix.shape[0] > 0:
		index.add(matrix)

	os.makedirs(os.path.dirname(index_path), exist_ok=True)
	faiss.write_index(index, index_path)

	os.makedirs(os.path.dirname(meta_path), exist_ok=True)
	with open(meta_path, "w", encoding="utf-8") as handle:
		json.dump(metadata, handle, indent=2)

	print(f"Indexed {len(metadata)} vectors for {modality}; saved index to {index_path} and metadata to {meta_path}")


if __name__ == "__main__":
	build_index(OPTICAL_DIR, embed_optical_file, OPTICAL_INDEX_PATH, OPTICAL_META_PATH, "optical")
	build_index(SAR_DIR, embed_sar_file, SAR_INDEX_PATH, SAR_META_PATH, "sar")
	print("Index build complete.")
