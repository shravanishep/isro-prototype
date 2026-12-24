"""Package a small real So2Sat test gallery for Streamlit Cloud."""

from __future__ import annotations

import argparse
import json
import shutil

import faiss
import h5py
import numpy as np

from src.config import DATA_RAW, INDEX_DIR, MODEL_DIR, ROOT

DEMO_DIR = ROOT / "data" / "demo"
DEMO_INDEX_DIR = DEMO_DIR / "indexes"
DEMO_MODEL_DIR = DEMO_DIR / "models"
MODEL_NAMES = ("baseline", "contrastive")
MODALITIES = ("optical", "sar", "multispectral")


def package_demo(limit: int = 500) -> dict:
    """Write a compact paired HDF5 subset, manifests, and matching FAISS indexes."""
    if limit < 5:
        raise ValueError("The deployment gallery must contain at least five samples")
    source_h5 = DATA_RAW / "testing.h5"
    if not source_h5.is_file():
        raise FileNotFoundError(f"Missing So2Sat test data: {source_h5}")

    canonical_path = INDEX_DIR / "contrastive_optical.json"
    if not canonical_path.is_file():
        raise FileNotFoundError("Build the contrastive test index before packaging the demo")
    canonical = json.loads(canonical_path.read_text(encoding="utf-8"))[:limit]
    if len(canonical) != limit:
        raise ValueError(f"Requested {limit} gallery samples but the contrastive optical index has {len(canonical)}")
    sample_ids = [item["sample_id"] for item in canonical]
    source_indices = [int(item["sample_index"]) for item in canonical]
    if source_indices != sorted(set(source_indices)):
        raise ValueError("Demo sample indices must be unique and in ascending order")

    for model_name in MODEL_NAMES:
        for modality in MODALITIES:
            metadata_path = INDEX_DIR / f"{model_name}_{modality}.json"
            index_path = INDEX_DIR / f"{model_name}_{modality}.faiss"
            if not metadata_path.is_file() or not index_path.is_file():
                raise FileNotFoundError(f"Missing index pair for {model_name}/{modality}")
            metadata = json.loads(metadata_path.read_text(encoding="utf-8"))[:limit]
            if len(metadata) != limit:
                raise ValueError(f"The {model_name}/{modality} index has fewer than {limit} metadata rows")
            if [item["sample_id"] for item in metadata] != sample_ids:
                raise ValueError(f"Sample order differs in the {model_name}/{modality} index")
            if faiss.read_index(str(index_path)).ntotal < len(metadata):
                raise ValueError(f"The {model_name}/{modality} index is shorter than its metadata")

    DEMO_INDEX_DIR.mkdir(parents=True, exist_ok=True)
    DEMO_MODEL_DIR.mkdir(parents=True, exist_ok=True)
    demo_h5 = DEMO_DIR / f"so2sat_test_{limit}.h5"
    demo_source = f"data/demo/{demo_h5.name}"
    with h5py.File(source_h5, "r") as source, h5py.File(demo_h5, "w") as target:
        for name in ("sen1", "sen2", "label"):
            # Half precision keeps the real imagery compact for Git-based Cloud deploys.
            samples = np.asarray(source[name][source_indices], dtype=np.float16)
            target.create_dataset(
                name,
                data=samples,
                compression="gzip",
                compression_opts=4,
                shuffle=True,
            )

    manifest = []
    for new_index, item in enumerate(canonical):
        manifest.append(
            {
                "sample_id": item["sample_id"],
                "source": demo_source,
                "index": new_index,
                "label": int(item["label"]),
                "class_name": item["class_name"],
                "split": "test",
            }
        )
    (DEMO_DIR / "manifest.jsonl").write_text(
        "".join(json.dumps(row) + "\n" for row in manifest), encoding="utf-8"
    )

    for model_name in MODEL_NAMES:
        for modality in MODALITIES:
            source_index = INDEX_DIR / f"{model_name}_{modality}.faiss"
            target_index = DEMO_INDEX_DIR / source_index.name
            index = faiss.read_index(str(source_index))
            vectors = np.asarray([index.reconstruct(i) for i in range(len(canonical))], dtype=np.float32)
            demo_index = faiss.IndexFlatIP(index.d)
            demo_index.add(vectors)
            faiss.write_index(demo_index, str(target_index))

            source_metadata = INDEX_DIR / f"{model_name}_{modality}.json"
            metadata = json.loads(source_metadata.read_text(encoding="utf-8"))[:limit]
            for new_index, item in enumerate(metadata):
                item["source"] = demo_source
                item["sample_index"] = new_index
            (DEMO_INDEX_DIR / source_metadata.name).write_text(
                json.dumps(metadata, indent=2), encoding="utf-8"
            )

    for artifact_name in ("contrastive_cnn.pt", "training_history.json"):
        artifact = MODEL_DIR / artifact_name
        if artifact.is_file():
            shutil.copy2(artifact, DEMO_MODEL_DIR / artifact.name)
    return {"samples": len(manifest), "h5_bytes": demo_h5.stat().st_size}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--limit", type=int, default=500)
    args = parser.parse_args()
    print(json.dumps(package_demo(args.limit), indent=2))


if __name__ == "__main__":
    main()
