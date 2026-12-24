import json
from pathlib import Path

import faiss
import numpy as np

from src import demo


def test_demo_gallery_loads_and_searches_paired_modalities(tmp_path, monkeypatch):
    demo_dir = tmp_path / "data" / "demo"
    index_dir = demo_dir / "indexes"
    index_dir.mkdir(parents=True)
    source = demo_dir / "so2sat_test_5.h5"
    source.write_bytes(b"demo")
    rows = [
        {"sample_id": f"sample_{position}", "source": "data/demo/so2sat_test_5.h5", "index": position,
         "label": position, "class_name": f"Class {position}", "split": "test"}
        for position in range(5)
    ]
    (demo_dir / "manifest.jsonl").write_text(
        "".join(json.dumps(row) + "\n" for row in rows), encoding="utf-8"
    )
    monkeypatch.setattr(demo, "DEMO_DIR", demo_dir)
    monkeypatch.setattr(demo, "DEMO_INDEX_DIR", index_dir)
    monkeypatch.setattr(demo, "ROOT", tmp_path)

    vectors = np.eye(5, dtype=np.float32)
    for model_name in demo.DEMO_MODELS:
        for modality in demo.DEMO_MODALITIES:
            index = faiss.IndexFlatIP(vectors.shape[1])
            index.add(vectors)
            stem = f"{model_name}_{modality}"
            faiss.write_index(index, str(index_dir / f"{stem}.faiss"))
            metadata = [
                {
                    "sample_id": f"sample_{position}",
                    "sample_index": position,
                    "label": position,
                    "class_name": f"Class {position}",
                    "modality": modality,
                    "model_version": model_name,
                    "source": "data/demo/so2sat_test_5.h5",
                }
                for position in range(5)
            ]
            (index_dir / f"{stem}.json").write_text(json.dumps(metadata), encoding="utf-8")

    assert demo.demo_gallery_available()
    _, optical_metadata = demo.load_demo_gallery("contrastive", "optical")
    assert optical_metadata[0]["sample_id"] == "sample_0"
    assert Path(optical_metadata[0]["source"]).as_posix().endswith("data/demo/so2sat_test_5.h5")

    result = demo.search_demo("contrastive", "optical", 0, "sar", top_k=5)
    assert result[0]["sample_id"] == "sample_0"
    assert result[0]["similarity"] == 1.0
