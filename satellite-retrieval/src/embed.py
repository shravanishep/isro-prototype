"""Embedding utilities for the satellite retrieval prototype.

This module provides a shared ResNet18-based embedding function for optical
and SAR tensors, along with file-level helpers for convenience.
"""

from typing import Optional

import numpy as np
import torch
from torch import nn
from torchvision.models import ResNet18_Weights, resnet18

from src.config import DEVICE, EMBED_DIM, IMG_SIZE
from src.preprocess import load_optical_tensor, load_sar_tensor


_MODEL: Optional[nn.Module] = None


def get_model() -> nn.Module:
	"""Return a lazily initialized pretrained ResNet18 feature extractor."""

	global _MODEL
	if _MODEL is None:
		model = resnet18(weights=ResNet18_Weights.DEFAULT)
		model.fc = nn.Identity()
		model = model.to(DEVICE)
		model.eval()
		_MODEL = model
	return _MODEL


def embed_array(arr: np.ndarray) -> np.ndarray:
	"""Embed a normalized 3-channel image array into a 512-d vector."""

	if arr.shape != (3, IMG_SIZE, IMG_SIZE):
		raise ValueError(f"Expected array shape (3, {IMG_SIZE}, {IMG_SIZE}), got {arr.shape}")

	mean = torch.tensor([0.485, 0.456, 0.406], dtype=torch.float32).view(3, 1, 1)
	std = torch.tensor([0.229, 0.224, 0.225], dtype=torch.float32).view(3, 1, 1)

	tensor = torch.from_numpy(arr.astype(np.float32, copy=False))
	tensor = (tensor - mean) / std
	tensor = tensor.unsqueeze(0).to(DEVICE)

	model = get_model()
	with torch.no_grad():
		embedding = model(tensor)

	vector = embedding.squeeze(0).detach().cpu().numpy().astype(np.float32)
	norm = float(np.linalg.norm(vector))
	vector = vector / (norm + 1e-8)
	return vector.astype(np.float32)


def embed_optical_file(filepath: str) -> np.ndarray:
	"""Load and embed an optical GeoTIFF file."""

	return embed_array(load_optical_tensor(filepath))


def embed_sar_file(filepath: str) -> np.ndarray:
	"""Load and embed a SAR GeoTIFF file."""

	return embed_array(load_sar_tensor(filepath))


def _first_file_in(directory: str) -> str:
	"""Return the first file found in a directory."""

	import os

	for name in sorted(os.listdir(directory)):
		path = os.path.join(directory, name)
		if os.path.isfile(path):
			return path
	raise FileNotFoundError(f"No files found in {directory}")


if __name__ == "__main__":
	import os

	optical_file = _first_file_in(os.path.join("data", "optical"))
	sar_file = _first_file_in(os.path.join("data", "sar"))

	optical_embedding = embed_optical_file(optical_file)
	sar_embedding = embed_sar_file(sar_file)

	print("optical", optical_embedding.shape, float(np.linalg.norm(optical_embedding)))
	print("sar", sar_embedding.shape, float(np.linalg.norm(sar_embedding)))
