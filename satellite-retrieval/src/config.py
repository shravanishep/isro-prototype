"""Central configuration for the satellite retrieval prototype.

This module defines shared paths, model dimensions, and the runtime device
selection used across preprocessing, embedding, indexing, and search code.
"""

import os

import torch


IMG_SIZE = 120
EMBED_DIM = 512
OPTICAL_DIR = "data/optical"
SAR_DIR = "data/sar"
INDEX_DIR = "data/index"
OPTICAL_INDEX_PATH = "data/index/optical.faiss"
SAR_INDEX_PATH = "data/index/sar.faiss"
OPTICAL_META_PATH = "data/index/optical_meta.json"
SAR_META_PATH = "data/index/sar_meta.json"
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

os.makedirs(INDEX_DIR, exist_ok=True)