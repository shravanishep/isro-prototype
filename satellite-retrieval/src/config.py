"""Shared paths and small project defaults."""

from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DATA_RAW = ROOT / "data" / "raw"
DATA_PROCESSED = ROOT / "data" / "processed"
ARTIFACTS = ROOT / "artifacts"
MODEL_DIR = ARTIFACTS / "models"
INDEX_DIR = ARTIFACTS / "indexes"
METRICS_DIR = ARTIFACTS / "metrics"
FIGURES_DIR = ARTIFACTS / "figures"
IMG_SIZE = 32
EMBED_DIM = 128
BASELINE_EMBED_DIM = 512
MODALITIES = ("optical", "sar", "multispectral")
CLASS_NAMES = (
    "Compact high-rise", "Compact mid-rise", "Compact low-rise",
    "Open high-rise", "Open mid-rise", "Open low-rise",
    "Lightweight low-rise", "Large low-rise", "Sparsely built",
    "Heavy industry", "Dense trees", "Scattered trees", "Bush, scrub",
    "Low plants", "Bare rock or paved", "Bare soil or sand", "Water",
)
