"""Preprocessing utilities for satellite GeoTIFF tiles.

This module loads Sentinel-2 optical and Sentinel-1 SAR tiles into normalized
numpy tensors suitable for downstream embedding and retrieval experiments.
"""

import os

import numpy as np
import rasterio
from rasterio.enums import Resampling

from src.config import IMG_SIZE
def _resize_with_rasterio(dataset: rasterio.io.DatasetReader, band_index: int) -> np.ndarray:
	"""Read and resize one band from a rasterio dataset."""

	return dataset.read(
		band_index,
		out_shape=(IMG_SIZE, IMG_SIZE),
		resampling=Resampling.bilinear,
	).astype(np.float32)


def _normalize_band(band: np.ndarray) -> np.ndarray:
	"""Normalize a band to [0, 1] using min-max scaling."""

	band_min = float(np.min(band))
	band_max = float(np.max(band))
	return ((band - band_min) / (band_max - band_min + 1e-8)).astype(np.float32)


def load_optical_tensor(filepath: str) -> np.ndarray:
	"""Load an optical GeoTIFF as a normalized 3-channel tensor."""

	try:
		with rasterio.open(filepath) as dataset:
			band_count = dataset.count
			if band_count >= 4:
				selected_indices = [4, 3, 2]
			else:
				selected_indices = list(range(1, min(band_count, 3) + 1))
				while len(selected_indices) < 3:
					selected_indices.append(selected_indices[-1])

			channels = []
			for band_index in selected_indices:
				band = _resize_with_rasterio(dataset, band_index)
				channels.append(_normalize_band(band))

			tensor = np.stack(channels, axis=0)
			return tensor.astype(np.float32)
	except Exception as exc:
		raise RuntimeError(f"Failed to load optical file: {filepath}") from exc


def load_sar_tensor(filepath: str) -> np.ndarray:
	"""Load a SAR GeoTIFF as a normalized 3-channel tensor."""

	try:
		with rasterio.open(filepath) as dataset:
			if dataset.count >= 2:
				vv = _resize_with_rasterio(dataset, 1)
				vh = _resize_with_rasterio(dataset, 2)
			else:
				vv = _resize_with_rasterio(dataset, 1)
				vh = vv.copy()

			vv_norm = _normalize_band(vv)
			vh_norm = _normalize_band(vh)
			diff = np.abs(vv_norm - vh_norm).astype(np.float32)

			tensor = np.stack([vv_norm, vh_norm, diff], axis=0)
			return tensor.astype(np.float32)
	except Exception as exc:
		raise RuntimeError(f"Failed to load SAR file: {filepath}") from exc


def _first_file_in(directory: str) -> str:
	"""Return the first file found in a directory."""

	for name in sorted(os.listdir(directory)):
		path = os.path.join(directory, name)
		if os.path.isfile(path):
			return path
	raise FileNotFoundError(f"No files found in {directory}")


if __name__ == "__main__":
	optical_file = _first_file_in(os.path.join("data", "optical"))
	sar_file = _first_file_in(os.path.join("data", "sar"))

	optical_tensor = load_optical_tensor(optical_file)
	sar_tensor = load_sar_tensor(sar_file)

	print(
		"optical",
		optical_tensor.shape,
		float(optical_tensor.min()),
		float(optical_tensor.max()),
	)
	print(
		"sar",
		sar_tensor.shape,
		float(sar_tensor.min()),
		float(sar_tensor.max()),
	)
