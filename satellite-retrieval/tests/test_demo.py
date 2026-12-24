import json
from pathlib import Path

import faiss
import numpy as np

from src import demo


def test_demo_gallery_loads_and_searches_paired_modalities(tmp_path, monkeypatch):
    index_dir = tmp_path / "data" / "index"
    index_dir.mkdir(parents=True)
    monkeypatch.setattr(demo, "DEMO_INDEX", index_dir)
    monkeypatch.setattr(demo, "ROOT", tmp_path)

    vectors = np.asarray([[1.0, 0.0], [0.0, 1.0]], dtype=np.float32)
    for modality in demo.DEMO_MODALITIES:
        index = faiss.IndexFlatIP(2)
        index.add(vectors)
        faiss.write_index(index, str(index_dir / f"{modality}.faiss"))
        metadata = [
            {
                "id": 0,
                "filepath": f"data/{modality}/water_00_{'opt' if modality == 'optical' else 'sar'}.tif",
                "tile_name": f"water_00_{'opt' if modality == 'optical' else 'sar'}",
            },
            {
                "id": 1,
                "filepath": f"data/{modality}/forest_00_{'opt' if modality == 'optical' else 'sar'}.tif",
                "tile_name": f"forest_00_{'opt' if modality == 'optical' else 'sar'}",
            },
        ]
        (index_dir / f"{modality}_meta.json").write_text(json.dumps(metadata), encoding="utf-8")

    assert demo.demo_gallery_available()
    _, optical_metadata = demo.load_demo_gallery("optical")
    assert optical_metadata[0]["sample_id"] == "water_00"
    assert Path(optical_metadata[0]["source"]).as_posix().endswith("data/optical/water_00_opt.tif")

    result = demo.search_demo("optical", 0, "sar", top_k=5)
    assert result[0]["sample_id"] == "water_00"
    assert result[0]["similarity"] == 1.0
