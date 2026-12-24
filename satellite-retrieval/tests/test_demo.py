import json
from pathlib import Path

import faiss
import numpy as np

from src import demo


def test_demo_gallery_loads_and_searches_paired_modalities(tmp_path, monkeypatch):
    demo_dir = tmp_path / "data" / "demo"
    index_dir = demo_dir / "indexes"
    index_dir.mkdir(parents=True)
    (demo_dir / "manifest.jsonl").write_text("{}\n", encoding="utf-8")
    (demo_dir / "so2sat_test_64.h5").write_bytes(b"demo")
    monkeypatch.setattr(demo, "DEMO_DIR", demo_dir)
    monkeypatch.setattr(demo, "DEMO_INDEX_DIR", index_dir)
    monkeypatch.setattr(demo, "ROOT", tmp_path)

    vectors = np.asarray([[1.0, 0.0], [0.0, 1.0]], dtype=np.float32)
    for model_name in demo.DEMO_MODELS:
        for modality in demo.DEMO_MODALITIES:
            index = faiss.IndexFlatIP(2)
            index.add(vectors)
            stem = f"{model_name}_{modality}"
            faiss.write_index(index, str(index_dir / f"{stem}.faiss"))
            metadata = [
                {
                    "sample_id": sample_id,
                    "sample_index": position,
                    "label": position,
                    "class_name": class_name,
                    "modality": modality,
                    "model_version": model_name,
                    "source": "data/demo/so2sat_test_64.h5",
                }
                for position, (sample_id, class_name) in enumerate(
                    (("water_00", "Water"), ("forest_00", "Dense trees"))
                )
            ]
            (index_dir / f"{stem}.json").write_text(json.dumps(metadata), encoding="utf-8")

    assert demo.demo_gallery_available()
    _, optical_metadata = demo.load_demo_gallery("contrastive", "optical")
    assert optical_metadata[0]["sample_id"] == "water_00"
    assert Path(optical_metadata[0]["source"]).as_posix().endswith("data/demo/so2sat_test_64.h5")

    result = demo.search_demo("contrastive", "optical", 0, "sar", top_k=5)
    assert result[0]["sample_id"] == "water_00"
    assert result[0]["similarity"] == 1.0
