"""Training entry point for the paired three-encoder contrastive CNN."""

from __future__ import annotations

import argparse
import json
import random
import time
from pathlib import Path

import h5py
import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset

from src.config import DATA_PROCESSED, MODALITIES, MODEL_DIR
from src.dataset import create_manifest, prepare_sources
from src.models import MultiModalContrastiveCNN, paired_info_nce
from src.preprocess import preprocess_multispectral, preprocess_optical, preprocess_sar


class PairedDataset(Dataset):
    def __init__(self, manifest: Path, split: str, stats: dict, limit: int | None = None):
        self.rows = [json.loads(line) for line in manifest.read_text(encoding="utf-8").splitlines()
                     if line and json.loads(line)["split"] == split]
        if limit:
            self.rows = self.rows[:limit]
        self.stats = stats
        self.handles = {}

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, index):
        row = self.rows[index]
        if row["source"] not in self.handles:
            self.handles[row["source"]] = h5py.File(row["source"], "r", swmr=True)
        h = self.handles[row["source"]]
        s1, s2 = h["sen1"][row["index"]], h["sen2"][row["index"]]
        arrays = (preprocess_optical(s2, **self.stats["optical"]),
                  preprocess_sar(s1, **self.stats["sar"]),
                  preprocess_multispectral(s2, **self.stats["multispectral"]))
        return tuple(torch.from_numpy(a) for a in arrays), int(row["label"])


def _seed_everything(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def training_statistics(manifest: Path) -> dict:
    """Compute channel means/stds from only the training rows, in a streaming pass."""
    rows = [json.loads(line) for line in manifest.read_text(encoding="utf-8").splitlines()
            if line and json.loads(line)["split"] == "train"]
    transforms = (preprocess_optical, preprocess_sar, preprocess_multispectral)
    totals = [None, None, None]
    squares = [None, None, None]
    count = 0
    handles = {}
    for row in rows:
        if row["source"] not in handles:
            handles[row["source"]] = h5py.File(row["source"], "r", swmr=True)
        handle = handles[row["source"]]
        s1, s2 = handle["sen1"][row["index"]], handle["sen2"][row["index"]]
        arrays = (transforms[0](s2, mean=np.zeros(3), std=np.ones(3)),
                  transforms[1](s1, mean=np.zeros(2), std=np.ones(2)),
                  transforms[2](s2, mean=np.zeros(10), std=np.ones(10)))
        for i, array in enumerate(arrays):
            sample_sum = array.sum(axis=(1, 2), dtype=np.float64)
            sample_sq = np.square(array, dtype=np.float64).sum(axis=(1, 2))
            totals[i] = sample_sum if totals[i] is None else totals[i] + sample_sum
            squares[i] = sample_sq if squares[i] is None else squares[i] + sample_sq
        count += array.shape[1] * array.shape[2]
    for handle in handles.values():
        handle.close()
    result = {}
    for name, total, square in zip(("optical", "sar", "multispectral"), totals, squares):
        mean = total / count
        std = np.sqrt(np.maximum(square / count - np.square(mean), 1e-6))
        result[name] = {"mean": mean.tolist(), "std": std.tolist()}
    return result


def train(args):
    _seed_everything(args.seed)
    paths, reports = prepare_sources()
    manifest = DATA_PROCESSED / "manifest.jsonl"
    if not manifest.exists():
        create_manifest(paths)
    stats_path = DATA_PROCESSED / "normalization_stats.json"
    if stats_path.exists() and not args.recompute_stats:
        stats = json.loads(stats_path.read_text(encoding="utf-8"))
    else:
        stats = training_statistics(manifest)
        stats_path.write_text(json.dumps(stats, indent=2), encoding="utf-8")
    train_data = PairedDataset(manifest, "train", stats, args.max_samples)
    val_data = PairedDataset(manifest, "validation", stats, args.max_samples)
    if not len(train_data) or not len(val_data):
        raise ValueError("Training and validation partitions must both contain samples")
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = MultiModalContrastiveCNN().to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.learning_rate, weight_decay=args.weight_decay)
    start_epoch, best_loss, stale = 0, float("inf"), 0
    MODEL_DIR.mkdir(parents=True, exist_ok=True)
    checkpoint = MODEL_DIR / "contrastive_cnn.pt"
    if args.resume and checkpoint.exists():
        state = torch.load(checkpoint, map_location=device, weights_only=False)
        model.load_state_dict(state["model"])
        optimizer.load_state_dict(state["optimizer"])
        start_epoch, best_loss = state["epoch"] + 1, state["best_val_loss"]
    train_loader = DataLoader(train_data, batch_size=args.batch_size, shuffle=True, num_workers=0)
    val_loader = DataLoader(val_data, batch_size=args.batch_size, shuffle=False, num_workers=0)
    history = []
    started = time.perf_counter()
    for epoch in range(start_epoch, args.epochs):
        epoch_values = []
        for inputs, labels in train_loader:
            inputs = [value.to(device) for value in inputs]
            labels = labels.to(device)
            model.train()
            optimizer.zero_grad(set_to_none=True)
            outputs = {name: model(tensor, name) for name, tensor in zip(MODALITIES, inputs)}
            loss = paired_info_nce(outputs, labels, args.temperature)
            loss.backward()
            optimizer.step()
            epoch_values.append(float(loss.detach().cpu()))
        model.eval()
        val_values = []
        with torch.no_grad():
            for inputs, labels in val_loader:
                inputs = [value.to(device) for value in inputs]
                labels = labels.to(device)
                outputs = {name: model(tensor, name) for name, tensor in zip(MODALITIES, inputs)}
                val_values.append(float(paired_info_nce(outputs, labels, args.temperature).cpu()))
        train_loss = float(np.mean(epoch_values))
        val_loss = float(np.mean(val_values))
        history.append({"epoch": epoch + 1, "train_loss": train_loss, "validation_loss": val_loss})
        print(f"epoch {epoch + 1}/{args.epochs} train={train_loss:.5f} val={val_loss:.5f}")
        if val_loss < best_loss:
            best_loss, stale = val_loss, 0
            torch.save({"model": model.state_dict(), "optimizer": optimizer.state_dict(),
                        "epoch": epoch, "best_val_loss": best_loss, "config": vars(args),
                        "dataset_schema": reports}, checkpoint)
        else:
            stale += 1
            if stale >= args.patience:
                break
    history_path = MODEL_DIR / "training_history.json"
    history_path.write_text(json.dumps(history, indent=2), encoding="utf-8")
    print(f"best validation loss={best_loss:.5f}; device={device}; elapsed={time.perf_counter()-started:.1f}s; checkpoint={checkpoint}")
    try:
        import mlflow
        tracking_db = MODEL_DIR.parent.parent / "mlflow.db"
        mlflow.set_tracking_uri(f"sqlite:///{tracking_db.as_posix()}")
        mlflow.set_experiment("terramatch")
        with mlflow.start_run(run_name="contrastive-cnn"):
            mlflow.log_params({**vars(args), "model": "three-encoder contrastive CNN", "device": str(device), "dataset": "So2Sat-LCZ42-v4"})
            for row in history:
                mlflow.log_metrics({"train_loss": row["train_loss"], "validation_loss": row["validation_loss"]}, step=row["epoch"])
            mlflow.log_artifact(str(checkpoint))
            mlflow.log_artifact(str(history_path))
    except ImportError:
        pass
    return checkpoint


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--epochs", type=int, default=8)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--learning-rate", type=float, default=0.001)
    parser.add_argument("--weight-decay", type=float, default=0.0001)
    parser.add_argument("--temperature", type=float, default=0.1)
    parser.add_argument("--patience", type=int, default=3)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--max-samples", type=int, default=None)
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--recompute-stats", action="store_true")
    train(parser.parse_args())


if __name__ == "__main__":
    main()
