"""Ranking metrics using semantic class labels as relevance."""

from __future__ import annotations

import numpy as np


def ranking_metrics(retrieved_labels, query_label: int, gallery_labels, k: int) -> dict[str, float]:
    gallery_labels = np.asarray(gallery_labels)
    retrieved = np.asarray(retrieved_labels[:k])
    relevant_total = int(np.count_nonzero(gallery_labels == query_label))
    if relevant_total == 0:
        return {f"precision@{k}": 0.0, f"recall@{k}": 0.0, f"f1@{k}": 0.0, f"map@{k}": 0.0}
    hits = (retrieved == query_label).astype(np.float64)
    precision = float(hits.sum() / k)
    recall = float(hits.sum() / relevant_total)
    f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
    precisions = np.cumsum(hits) / np.arange(1, len(hits) + 1)
    average_precision = float(np.sum(precisions * hits) / min(relevant_total, k))
    return {f"precision@{k}": precision, f"recall@{k}": recall, f"f1@{k}": f1, f"map@{k}": average_precision}
