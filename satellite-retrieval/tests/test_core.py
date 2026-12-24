import json

import h5py
import numpy as np
import pytest

from src.metrics import ranking_metrics
from src.preprocess import preprocess_multispectral, preprocess_optical, preprocess_sar


def test_modality_preprocessing_shapes_and_finite_values():
    sen2 = np.random.default_rng(2).random((32, 32, 10), dtype=np.float32)
    sen2[0, 0, 0] = np.nan
    sen1 = np.random.default_rng(3).random((32, 32, 8), dtype=np.float32)
    assert preprocess_optical(sen2).shape == (3, 32, 32)
    assert preprocess_sar(sen1).shape == (2, 32, 32)
    assert preprocess_multispectral(sen2).shape == (10, 32, 32)
    assert np.isfinite(preprocess_optical(sen2)).all()


def test_optical_band_order_is_b04_b03_b02():
    image = np.zeros((32, 32, 10), dtype=np.float32)
    image[..., 0], image[..., 1], image[..., 2] = .1, .2, .3
    result = preprocess_optical(image, mean=np.zeros(3), std=np.ones(3))
    assert np.allclose(result[:, 8, 8], [.3, .2, .1])


def test_metric_uses_all_relevant_gallery_items_for_recall():
    result = ranking_metrics([1, 2, 1, 3, 4], query_label=1, gallery_labels=[1, 1, 1, 2, 3], k=5)
    assert result["precision@5"] == pytest.approx(.4)
    assert result["recall@5"] == pytest.approx(2 / 3)
    assert 0 <= result["map@5"] <= 1


def test_h5_loader_preserves_paired_sample_alignment(tmp_path):
    from src.dataset import So2SatDataset

    path = tmp_path / "paired.h5"
    with h5py.File(path, "w") as file:
        file["sen1"] = np.ones((2, 32, 32, 8), dtype=np.float32)
        file["sen2"] = np.ones((2, 32, 32, 10), dtype=np.float32) * 2
        file["label"] = np.eye(17, dtype=np.float32)[[3, 4]]
    manifest = tmp_path / "manifest.jsonl"
    manifest.write_text("\n".join(json.dumps({"split": "train", "source": str(path), "index": i,
                                                "label": i + 3, "sample_id": f"fixture:{i}"}) for i in range(2)))
    dataset = So2SatDataset(manifest, "train", "multispectral")
    image, label, sample_id = dataset[1]
    assert tuple(image.shape) == (10, 32, 32)
    assert label == 4 and sample_id == "fixture:1"


def test_contrastive_model_forward_is_normalized():
    torch = pytest.importorskip("torch")
    from src.models import MultiModalContrastiveCNN

    model = MultiModalContrastiveCNN().eval()
    with torch.no_grad():
        output = model(torch.rand(2, 10, 32, 32), "multispectral")
    assert output.shape == (2, 128)
    assert torch.allclose(output.norm(dim=1), torch.ones(2), atol=1e-5)


def test_faiss_topk_ranking_and_metadata_alignment():
    faiss = pytest.importorskip("faiss")
    vectors = np.eye(3, dtype=np.float32)
    index = faiss.IndexFlatIP(3)
    index.add(vectors)
    scores, positions = index.search(vectors[[0]], 2)
    metadata = [{"sample_id": str(i)} for i in range(3)]
    assert [metadata[int(i)]["sample_id"] for i in positions[0]] == ["0", "1"]
    assert scores[0, 0] > scores[0, 1]
