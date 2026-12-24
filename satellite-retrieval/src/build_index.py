"""Batch gallery embedding and FAISS IndexFlatIP persistence for three modalities."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import faiss
import h5py
import numpy as np
import torch

from src.config import DATA_PROCESSED, INDEX_DIR, MODALITIES
from src.dataset import create_manifest, prepare_sources
from src.models import MultiModalContrastiveCNN, ResNet18Baseline
from src.preprocess import preprocess_multispectral, preprocess_optical, preprocess_sar


def _read_rows(manifest: Path, split: str, limit: int | None):
    rows = [json.loads(line) for line in manifest.read_text(encoding="utf-8").splitlines()
            if line and json.loads(line)["split"] == split]
    return rows[:limit] if limit else rows


def _array_for(row, modality, handle, stats=None):
    s1, s2 = handle["sen1"][row["index"]], handle["sen2"][row["index"]]
    if modality == "optical":
        return preprocess_optical(s2, **(stats or {}))
    if modality == "sar":
        return preprocess_sar(s1, **(stats or {}))
    return preprocess_multispectral(s2, **(stats or {}))


def _load_encoder(model_name: str, device):
    if model_name == "contrastive":
        model = MultiModalContrastiveCNN()
        path = Path(__file__).resolve().parents[1] / "artifacts" / "models" / "contrastive_cnn.pt"
        if not path.exists():
            raise FileNotFoundError("Train first: python -m src.train")
        model.load_state_dict(torch.load(path, map_location=device, weights_only=False)["model"])
        model.eval().to(device)
        return model
    model = ResNet18Baseline(pretrained=True).eval().to(device)
    return model


def build_indexes(model_name="contrastive", split="test", limit=None, batch_size=64):
    paths, _ = prepare_sources()
    manifest = DATA_PROCESSED / "manifest.jsonl"
    if not manifest.exists():
        create_manifest(paths)
    rows = _read_rows(manifest, split, limit)
    if not rows:
        raise ValueError(f"No rows in split {split}")
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = _load_encoder(model_name, device)
    stats_path = Path(__file__).resolve().parents[1] / "data" / "processed" / "normalization_stats.json"
    stats = json.loads(stats_path.read_text(encoding="utf-8")) if model_name == "contrastive" and stats_path.exists() else {}
    INDEX_DIR.mkdir(parents=True, exist_ok=True)
    handles, results = {}, {}
    for modality in MODALITIES:
        vectors, metadata = [], []
        for start in range(0, len(rows), batch_size):
            batch_rows = rows[start:start + batch_size]
            inputs = []
            for row in batch_rows:
                if row["source"] not in handles:
                    handles[row["source"]] = h5py.File(row["source"], "r", swmr=True)
                inputs.append(_array_for(row, modality, handles[row["source"]], stats.get(modality, {})))
            tensor = torch.from_numpy(np.stack(inputs)).to(device)
            with torch.no_grad():
                if model_name == "contrastive":
                    vectors_batch = model(tensor, modality).cpu().numpy()
                else:
                    # ResNet RGB baseline compresses SAR into [VV,VH,mean] and
                    # multispectral into Sentinel-2 [B04,B03,B02].
                    if modality == "sar":
                        tensor = torch.stack([tensor[:, 1], tensor[:, 0], tensor.mean(dim=1)], dim=1)
                    elif modality == "multispectral":
                        tensor = tensor[:, [2, 1, 0]]
                    tensor = (tensor - tensor.amin(dim=(2, 3), keepdim=True)) / (tensor.amax(dim=(2, 3), keepdim=True) - tensor.amin(dim=(2, 3), keepdim=True) + 1e-6)
                    mean = torch.tensor([.485, .456, .406], device=device).view(1, 3, 1, 1)
                    std = torch.tensor([.229, .224, .225], device=device).view(1, 3, 1, 1)
                    tensor = (tensor - mean) / std
                    vectors_batch = model(tensor).cpu().numpy()
            vectors.extend(vectors_batch.astype(np.float32))
            metadata.extend({"sample_id": row["sample_id"], "label": row["label"], "class_name": row["class_name"],
                             "modality": modality, "source": row["source"], "sample_index": row["index"],
                             "model_version": model_name} for row in batch_rows)
        matrix = np.asarray(vectors, dtype=np.float32)
        faiss.normalize_L2(matrix)
        index = faiss.IndexFlatIP(matrix.shape[1])
        index.add(matrix)
        stem = f"{model_name}_{modality}"
        faiss.write_index(index, str(INDEX_DIR / f"{stem}.faiss"))
        (INDEX_DIR / f"{stem}.json").write_text(json.dumps(metadata), encoding="utf-8")
        results[modality] = int(index.ntotal)
    for handle in handles.values():
        handle.close()
    print(json.dumps({"model": model_name, "split": split, "indexed": results}, indent=2))
    return results


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", choices=("baseline", "contrastive"), default="contrastive")
    parser.add_argument("--split", choices=("train", "validation", "test"), default="test")
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument("--batch-size", type=int, default=64)
    args = parser.parse_args()
    build_indexes(args.model, args.split, args.limit, args.batch_size)


if __name__ == "__main__":
    main()
