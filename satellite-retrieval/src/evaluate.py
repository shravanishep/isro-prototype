"""Reproducible retrieval evaluation of baseline and trained encoders."""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import faiss
import h5py
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch

from src.config import DATA_PROCESSED, METRICS_DIR, MODALITIES
from src.dataset import create_manifest, prepare_sources
from src.metrics import ranking_metrics
from src.models import MultiModalContrastiveCNN, ResNet18Baseline
from src.preprocess import preprocess_multispectral, preprocess_optical, preprocess_sar

DIRECTIONS = (("optical", "optical"), ("sar", "sar"), ("multispectral", "multispectral"),
              ("optical", "sar"), ("sar", "optical"), ("optical", "multispectral"),
              ("multispectral", "optical"))


def _embed(model_name, rows, batch_size, device):
    if model_name == "baseline":
        model = ResNet18Baseline(pretrained=True).to(device).eval()
    else:
        model = MultiModalContrastiveCNN().to(device).eval()
        path = Path(__file__).resolve().parents[1] / "artifacts" / "models" / "contrastive_cnn.pt"
        model.load_state_dict(torch.load(path, map_location=device, weights_only=False)["model"])
    stats_path = Path(__file__).resolve().parents[1] / "data" / "processed" / "normalization_stats.json"
    stats = json.loads(stats_path.read_text(encoding="utf-8")) if model_name == "contrastive" and stats_path.exists() else {}
    handles, vectors, labels, ids, elapsed = {}, {}, {}, {}, {}
    preprocess = {"optical": preprocess_optical, "sar": preprocess_sar, "multispectral": preprocess_multispectral}
    for modality in MODALITIES:
        modality_vectors, modality_elapsed = [], []
        for start in range(0, len(rows), batch_size):
            chunk = rows[start:start + batch_size]
            arrays = []
            for row in chunk:
                if row["source"] not in handles:
                    handles[row["source"]] = h5py.File(row["source"], "r", swmr=True)
                h = handles[row["source"]]
                s1, s2 = h["sen1"][row["index"]], h["sen2"][row["index"]]
                arrays.append(preprocess[modality](s1 if modality == "sar" else s2, **stats.get(modality, {})))
            tensor = torch.from_numpy(np.stack(arrays)).to(device)
            if model_name == "baseline":
                if modality == "sar":
                    tensor = torch.stack([tensor[:, 1], tensor[:, 0], tensor.mean(dim=1)], dim=1)
                elif modality == "multispectral":
                    tensor = tensor[:, [2, 1, 0]]
                low, high = tensor.amin(dim=(2, 3), keepdim=True), tensor.amax(dim=(2, 3), keepdim=True)
                tensor = (tensor - low) / (high - low + 1e-6)
                mean = torch.tensor([.485, .456, .406], device=device).view(1, 3, 1, 1)
                std = torch.tensor([.229, .224, .225], device=device).view(1, 3, 1, 1)
                tensor = (tensor - mean) / std
            started = time.perf_counter()
            with torch.no_grad():
                output = model(tensor) if model_name == "baseline" else model(tensor, modality)
            duration = time.perf_counter() - started
            modality_elapsed.extend([duration / len(chunk)] * len(chunk))
            modality_vectors.extend(output.cpu().numpy())
        vectors[modality] = np.asarray(modality_vectors, dtype=np.float32)
        faiss.normalize_L2(vectors[modality])
        labels[modality] = np.asarray([row["label"] for row in rows])
        ids[modality] = [row["sample_id"] for row in rows]
        elapsed[modality] = np.asarray(modality_elapsed)
    for handle in handles.values():
        handle.close()
    return vectors, labels, ids, elapsed


def evaluate_model(model_name, rows, batch_size=64, device=None):
    device = device or torch.device("cuda" if torch.cuda.is_available() else "cpu")
    vectors, labels, ids, embedding_time = _embed(model_name, rows, batch_size, device)
    records = []
    k_max = min(10, len(rows))
    for query_modality, target_modality in DIRECTIONS:
        index = faiss.IndexFlatIP(vectors[target_modality].shape[1])
        index.add(vectors[target_modality])
        aggregate = {f"{metric}@{k}": [] for k in (5, 10) for metric in ("precision", "recall", "f1", "map")}
        search_times, end_to_end = [], []
        for qpos, query in enumerate(vectors[query_modality]):
            request_k = min(k_max + (1 if query_modality == target_modality else 0), len(rows))
            start = time.perf_counter()
            scores, positions = index.search(query.reshape(1, -1), request_k)
            duration = time.perf_counter() - start
            ranked = [(int(pos), float(score)) for pos, score in zip(positions[0], scores[0]) if pos >= 0]
            if query_modality == target_modality:
                ranked = [(pos, score) for pos, score in ranked if ids[target_modality][pos] != ids[query_modality][qpos]]
            search_times.append(duration)
            end_to_end.append(float(embedding_time[query_modality][qpos]) + duration)
            ranked_labels = [labels[target_modality][pos] for pos, _ in ranked]
            for k in (5, 10):
                kk = min(k, len(rows) - (query_modality == target_modality))
                gallery_labels = labels[target_modality]
                if query_modality == target_modality:
                    gallery_labels = np.delete(gallery_labels, qpos)
                values = ranking_metrics(ranked_labels, int(labels[query_modality][qpos]), gallery_labels, kk)
                for key, value in values.items():
                    aggregate[key.replace(f"@{kk}", f"@{k}")].append(value)
        row = {"model": model_name, "query_modality": query_modality, "target_modality": target_modality,
               "direction": f"{query_modality}->{target_modality}", "queries": len(rows),
               "average_embedding_seconds": float(embedding_time[query_modality].mean()),
               "average_faiss_search_seconds": float(np.mean(search_times)),
               "average_end_to_end_seconds": float(np.mean(end_to_end))}
        row.update({key: float(np.mean(values)) if values else 0.0 for key, values in aggregate.items()})
        records.append(row)
    return records


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--max-test-samples", type=int, default=None)
    parser.add_argument("--batch-size", type=int, default=64)
    args = parser.parse_args()
    paths, _ = prepare_sources()
    manifest = DATA_PROCESSED / "manifest.jsonl"
    if not manifest.exists():
        create_manifest(paths)
    rows = [json.loads(line) for line in manifest.read_text(encoding="utf-8").splitlines()
            if line and json.loads(line)["split"] == "test"]
    if args.max_test_samples:
        rows = rows[:args.max_test_samples]
    if not (Path(__file__).resolve().parents[1] / "artifacts/models/contrastive_cnn.pt").exists():
        raise FileNotFoundError("Train contrastive model before evaluation")
    records = evaluate_model("baseline", rows, args.batch_size)
    records += evaluate_model("contrastive", rows, args.batch_size)
    df = pd.DataFrame(records)
    metric_columns = [column for column in df.columns if column.endswith(("@5", "@10"))]
    timing_columns = ["average_embedding_seconds", "average_faiss_search_seconds", "average_end_to_end_seconds"]
    aggregate_rows = []
    for model_name, model_rows in df.groupby("model"):
        for group_name, mask in (
            ("aggregate_same_modal", model_rows["query_modality"] == model_rows["target_modality"]),
            ("aggregate_cross_modal", model_rows["query_modality"] != model_rows["target_modality"]),
        ):
            selected = model_rows[mask]
            aggregate = {"model": model_name, "direction": group_name, "queries": int(selected["queries"].sum())}
            aggregate.update({column: float(selected[column].mean()) for column in metric_columns + timing_columns})
            aggregate_rows.append(aggregate)
    df = pd.concat([df, pd.DataFrame(aggregate_rows)], ignore_index=True)
    METRICS_DIR.mkdir(parents=True, exist_ok=True)
    df.to_csv(METRICS_DIR / "evaluation_results.csv", index=False)
    (METRICS_DIR / "evaluation_results.json").write_text(json.dumps(records, indent=2), encoding="utf-8")
    (METRICS_DIR / "evaluation_metadata.json").write_text(json.dumps({
        "dataset": "So2Sat-LCZ42-v4", "split": "testing.h5", "query_count": len(rows),
        "scope": "sampled held-out evaluation" if args.max_test_samples else "full held-out test set",
        "ap_at_k": "sum precision at relevant ranks up to K divided by min(total relevant gallery items, K)",
        "same_modal_query_excluded": True, "cross_modal_aligned_counterpart_in_gallery": True,
    }, indent=2), encoding="utf-8")
    fig, ax = plt.subplots(figsize=(11, 5))
    df.pivot(index="direction", columns="model", values="f1@5").plot(kind="bar", ax=ax)
    ax.set_ylabel("F1@5")
    ax.set_title("TerraMatch retrieval comparison")
    fig.tight_layout()
    out = Path(__file__).resolve().parents[1] / "artifacts/figures/model_comparison.png"
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=160)
    print(df[["model", "direction", "precision@5", "recall@5", "f1@5", "map@5"]].to_string(index=False))


if __name__ == "__main__":
    main()
