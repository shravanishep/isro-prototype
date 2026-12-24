"""Lazy HDF5 access, reproducible manifests, and safe archive preparation."""

from __future__ import annotations

import gzip
import json
import shutil
from pathlib import Path

import h5py
import numpy as np
from sklearn.model_selection import train_test_split

from src.config import CLASS_NAMES, DATA_PROCESSED, DATA_RAW
from src.preprocess import preprocess_multispectral, preprocess_optical, preprocess_sar

RANDOM_STATE = 42


def source_files(raw_dir: Path = DATA_RAW) -> dict[str, Path]:
    """Locate expected source files and reject missing archives clearly."""
    found = {}
    for split in ("validation", "testing", "training"):
        options = (raw_dir / f"{split}.h5", raw_dir / f"{split}.h5.gz")
        path = next((item for item in options if item.exists()), None)
        if path is not None:
            found[split] = path
    required = {"validation", "testing"}
    if not required.issubset(found):
        raise FileNotFoundError(f"Expected validation and testing HDF5 files under {raw_dir}")
    return found


def extract_archive(path: Path) -> Path:
    """Extract .h5.gz beside its archive, keeping the archive and checking free space."""
    if path.suffix != ".gz":
        return path
    destination = path.with_suffix("")
    if destination.exists() and destination.stat().st_size:
        return destination
    free = shutil.disk_usage(path.parent).free
    # The exact uncompressed length is not available in gzip's 32-bit footer for
    # multi-gigabyte files. Reserve a conservative 4x archive size before writing.
    reserve = path.stat().st_size * 4
    if free < reserve:
        raise OSError(f"Insufficient free disk space: need about {reserve:,} bytes, have {free:,}")
    partial = destination.with_suffix(destination.suffix + ".partial")
    try:
        with gzip.open(path, "rb") as source, partial.open("wb") as target:
            shutil.copyfileobj(source, target, length=8 * 1024 * 1024)
        partial.replace(destination)
    except Exception:
        partial.unlink(missing_ok=True)
        raise
    return destination


def inspect_h5(path: Path) -> dict:
    with h5py.File(path, "r") as handle:
        report = {key: {"shape": list(handle[key].shape), "dtype": str(handle[key].dtype)} for key in handle}
    expected = {"sen1": [32, 32, 8], "sen2": [32, 32, 10], "label": [17]}
    for key, tail in expected.items():
        if key not in report or report[key]["shape"][1:] != tail:
            raise ValueError(f"Unexpected {key} schema in {path}: {report.get(key)}")
    return report


def prepare_sources(raw_dir: Path = DATA_RAW) -> tuple[dict[str, Path], dict[str, dict]]:
    paths = source_files(raw_dir)
    extracted = {name: extract_archive(path) for name, path in paths.items()}
    return extracted, {name: inspect_h5(path) for name, path in extracted.items()}


def labels_for(path: Path) -> np.ndarray:
    with h5py.File(path, "r") as handle:
        return np.asarray(handle["label"]).argmax(axis=1).astype(np.int64)


def create_manifest(paths: dict[str, Path], output_dir: Path = DATA_PROCESSED) -> Path:
    """Split validation 80/20 with stratification; testing is held out untouched."""
    output_dir.mkdir(parents=True, exist_ok=True)
    val_path, test_path = paths["validation"], paths["testing"]
    labels = labels_for(val_path)
    indices = np.arange(len(labels))
    train_idx, valid_idx = train_test_split(
        indices, test_size=0.20, random_state=RANDOM_STATE, stratify=labels
    )
    rows = []
    for split, source, items, target_labels in (
        ("train", val_path, train_idx, labels),
        ("validation", val_path, valid_idx, labels),
        ("test", test_path, np.arange(inspect_h5(test_path)["label"]["shape"][0]), None),
    ):
        if target_labels is None:
            target_labels = labels_for(source)
        rows.extend({"sample_id": f"{source.stem}:{int(i):06d}", "source": str(source),
                     "index": int(i), "label": int(target_labels[i]), "class_name": CLASS_NAMES[int(target_labels[i])],
                     "split": split} for i in items)
    manifest = output_dir / "manifest.jsonl"
    with manifest.open("w", encoding="utf-8") as out:
        for row in rows:
            out.write(json.dumps(row) + "\n")
    split_info = {name: int(sum(row["split"] == name for row in rows)) for name in ("train", "validation", "test")}
    with (output_dir / "split_summary.json").open("w", encoding="utf-8") as out:
        json.dump({"seed": RANDOM_STATE, "method": "stratified random split of original validation file; custom experimental split",
                   "counts": split_info, "spatial_group_metadata_used": False}, out, indent=2)
    return manifest


class So2SatDataset:
    """A torch Dataset-like lazy reader; torch is imported only at construction."""

    def __init__(self, manifest_path: Path, split: str, modality: str, stats: dict | None = None):
        import json

        import torch

        if modality not in ("optical", "sar", "multispectral"):
            raise ValueError(f"Unsupported modality: {modality}")
        self.rows = [json.loads(line) for line in Path(manifest_path).read_text(encoding="utf-8").splitlines()
                     if line and json.loads(line)["split"] == split]
        self.modality, self.stats = modality, stats
        self._handles = {}
        self.torch = torch

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, item):
        row = self.rows[item]
        key = row["source"]
        if key not in self._handles:
            self._handles[key] = h5py.File(key, "r", swmr=True)
        handle = self._handles[key]
        sen1 = handle["sen1"][row["index"]]
        sen2 = handle["sen2"][row["index"]]
        if self.modality == "optical":
            array = preprocess_optical(sen2, **(self.stats or {}))
        elif self.modality == "sar":
            array = preprocess_sar(sen1, **(self.stats or {}))
        else:
            array = preprocess_multispectral(sen2, **(self.stats or {}))
        return self.torch.from_numpy(array), int(row["label"]), row["sample_id"]

    def __del__(self):
        for handle in getattr(self, "_handles", {}).values():
            handle.close()

