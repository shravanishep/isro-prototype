"""TerraMatch dashboard for paired satellite image retrieval."""

from __future__ import annotations

import json
import logging
import time
from html import escape

import numpy as np
import pandas as pd
import streamlit as st

from src.config import (
    ARTIFACTS,
    CLASS_NAMES,
    DATA_PROCESSED,
    INDEX_DIR,
    MODALITIES,
    ROOT,
)
from src.demo import (
    demo_gallery_available,
    load_demo_gallery,
    search_demo,
)
from src.preprocess import (
    display_rgb,
    display_sar,
    preprocess_multispectral,
    preprocess_optical,
    preprocess_sar,
)
from src.search import load_index, search

LOGGER = logging.getLogger("terramatch.retrieval")
logging.basicConfig(
    filename=str(ARTIFACTS / "retrieval.log") if ARTIFACTS.exists() else "retrieval.log",
    level=logging.INFO,
    format="%(asctime)s %(message)s",
)
st.set_page_config(
    page_title="TerraMatch · Satellite retrieval",
    page_icon=":material/satellite_alt:",
    layout="wide",
)

PAGES = ["Home", "Image retrieval", "Dataset explorer", "Model performance", "MLOps overview"]
st.sidebar.title("TerraMatch", icon=":material/satellite_alt:")
page = st.sidebar.selectbox("Navigate", PAGES, label_visibility="collapsed")
st.sidebar.caption("Sentinel-1 + Sentinel-2 retrieval")


@st.cache_data(show_spinner=False)
def load_manifest():
    path = DATA_PROCESSED / "manifest.jsonl"
    if not path.exists() and demo_gallery_available():
        path = ROOT / "data" / "demo" / "manifest.jsonl"
    if not path.exists():
        return []
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line]


def using_deployment_demo():
    return not (DATA_PROCESSED / "manifest.jsonl").exists() and demo_gallery_available()


@st.cache_resource(show_spinner=False)
def get_encoder(model_name):
    import torch

    from src.models import MultiModalContrastiveCNN, ResNet18Baseline

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if model_name == "contrastive":
        model = MultiModalContrastiveCNN()
        path = ARTIFACTS / "models" / "contrastive_cnn.pt"
        if not path.exists():
            raise FileNotFoundError("Trained checkpoint not found. Run python -m src.train.")
        model.load_state_dict(torch.load(path, map_location=device, weights_only=False)["model"])
    else:
        model = ResNet18Baseline(pretrained=True)
    return model.to(device).eval(), device


@st.cache_resource(show_spinner=False)
def get_index(model_name, modality):
    return load_index(model_name, modality)


def indexed_count(model_name, modality):
    path = INDEX_DIR / f"{model_name}_{modality}.json"
    if not path.exists() and using_deployment_demo():
        path = ROOT / "data" / "demo" / "indexes" / f"{model_name}_{modality}.json"
    if not path.exists():
        return None
    try:
        return len(json.loads(path.read_text(encoding="utf-8")))
    except (OSError, json.JSONDecodeError):
        return None


def read_pair(row):
    from pathlib import Path

    import h5py

    source = Path(row["source"])
    if not source.is_absolute():
        source = ROOT / source
    with h5py.File(source, "r", swmr=True) as handle:
        return handle["sen1"][row["index"]], handle["sen2"][row["index"]]


@st.cache_resource(show_spinner=False)
def get_demo_gallery(model_name, modality):
    return load_demo_gallery(model_name, modality)


def render_demo_retrieval(candidates):
    st.info(
        f"This cloud demo uses {len(candidates):,} paired samples from the real So2Sat-LCZ42 test split. "
        "The full 24,188-sample test gallery stays in the local MLOps workspace."
    )
    controls = st.columns(4)
    query_modality = controls[0].selectbox("Query sensor", MODALITIES)
    target_modality = controls[1].selectbox("Find matches in", MODALITIES)
    model_name = controls[2].selectbox("Model", ["contrastive", "baseline"])
    top_k = controls[3].segmented_control("Results", [5, 10], default=5)
    if model_name == "contrastive":
        history_path = ROOT / "data" / "demo" / "models" / "training_history.json"
        if history_path.is_file():
            history = json.loads(history_path.read_text(encoding="utf-8"))
            st.caption(f"Contrastive checkpoint training log: {len(history)} completed epochs on the paired training split.")
    selected = st.selectbox(
        "So2Sat test sample",
        range(len(candidates)),
        format_func=lambda i: f"{candidates[i]['class_name']} · {candidates[i]['sample_id']}",
    )
    row = candidates[selected]
    _, query_metadata = get_demo_gallery(model_name, query_modality)
    query_position = next(i for i, item in enumerate(query_metadata) if item["sample_id"] == row["sample_id"])
    results = search_demo(model_name, query_modality, query_position, target_modality, top_k or 5)
    sen1, sen2 = read_pair(row)
    query_array = sen1 if query_modality == "sar" else sen2

    query_col, result_col = st.columns([1, 3])
    with query_col:
        st.subheader("Query")
        show_sample(query_array, query_modality, f"{query_modality.title()} · {row['class_name']}")
    with result_col:
        st.subheader("Ranked matches")
        st.caption(f"{model_name.title()} embeddings · So2Sat-LCZ42 · {len(candidates):,}-sample cloud gallery")
        tiles = st.columns(min(5, len(results))) if results else []
        for position, result in enumerate(results):
            target_sar, target_optical = read_pair(
                {"source": result["source"], "index": result["sample_index"]}
            )
            target_array = target_sar if target_modality == "sar" else target_optical
            with tiles[position % len(tiles)]:
                show_sample(target_array, target_modality, f"Rank {position + 1} · {result['class_name']}")
                st.metric("Cosine similarity", f"{result['similarity']:.4f}")

    st.caption("The selected query uses its stored embedding, so cloud search does not need the training checkpoint.")


def render_progress_groups(frame, metric):
    max_value = max(float(frame[metric].max()), 1e-9)
    for direction, group in frame.groupby("direction", sort=False):
        st.markdown(f"**{escape(str(direction))}**")
        columns = st.columns(max(1, len(group)))
        for column, (_, row) in zip(columns, group.iterrows()):
            value = float(row[metric])
            column.caption(f"{row['model']}: {value:.3f}")
            column.progress(min(100, max(0, round(value / max_value * 100))))


def render_html_table(frame):
    st.markdown(frame.to_html(index=False, escape=True, float_format=lambda value: f"{value:.3f}"), unsafe_allow_html=True)


def normalization_stats(model_name):
    path = DATA_PROCESSED / "normalization_stats.json"
    return json.loads(path.read_text(encoding="utf-8")) if model_name == "contrastive" and path.exists() else {}


def preprocess(source, modality, model_name):
    stats = normalization_stats(model_name).get(modality, {})
    if modality == "sar":
        return preprocess_sar(source, **stats)
    if modality == "optical":
        return preprocess_optical(source, **stats)
    return preprocess_multispectral(source, **stats)


def encode(array, modality, model_name):
    import torch

    model, device = get_encoder(model_name)
    tensor = torch.from_numpy(array[None].astype(np.float32)).to(device)
    if model_name == "baseline":
        if modality == "sar":
            tensor = torch.stack([tensor[:, 1], tensor[:, 0], tensor.mean(1)], dim=1)
        elif modality == "multispectral":
            tensor = tensor[:, [2, 1, 0]]
        low = tensor.amin(dim=(2, 3), keepdim=True)
        high = tensor.amax(dim=(2, 3), keepdim=True)
        tensor = (tensor - low) / (high - low + 1e-6)
        mean = torch.tensor([.485, .456, .406], device=device).view(1, 3, 1, 1)
        std = torch.tensor([.229, .224, .225], device=device).view(1, 3, 1, 1)
        tensor = (tensor - mean) / std
    started = time.perf_counter()
    with torch.no_grad():
        vector = model(tensor) if model_name == "baseline" else model(tensor, modality)
    return vector[0].cpu().numpy(), time.perf_counter() - started


def show_sample(array, modality, caption):
    image = display_sar(array) if modality == "sar" else display_rgb(array)
    st.image(image, caption=caption, width="stretch", alt=caption)


if page == "Home":
    st.title("TerraMatch", icon=":material/satellite_alt:")
    st.write("Find similar places across satellite sensors using paired Sentinel-1 and Sentinel-2 imagery.")
    manifest = load_manifest()
    if using_deployment_demo():
        _, demo_metadata = get_demo_gallery("contrastive", "optical")
        cols = st.columns(4)
        cols[0].metric("Gallery", "Ready")
        cols[1].metric("So2Sat pairs", f"{len(demo_metadata):,}")
        cols[2].metric("Sensors", "3")
        cols[3].metric("Search", "Ready")
        st.info("This deployment uses a small real So2Sat-LCZ42 test subset. The full dataset remains in the local MLOps workspace.")
    else:
        counts = pd.Series([row["split"] for row in manifest]).value_counts() if manifest else pd.Series(dtype=int)
        cols = st.columns(4)
        cols[0].metric("Validation source", f"{counts.get('train', 0) + counts.get('validation', 0):,}")
        cols[1].metric("Training partition", f"{counts.get('train', 0):,}")
        cols[2].metric("Held-out test", f"{counts.get('test', 0):,}")
        cols[3].metric("Modalities", "3")
    st.subheader("How retrieval works")
    with st.container(border=True):
        if using_deployment_demo():
            st.write("1. Choose a paired So2Sat test sample and sensor.")
            st.write("2. Reuse its stored baseline or contrastive embedding.")
            st.write("3. Search the target sensor’s FAISS gallery and inspect the ranked matches.")
        else:
            st.write("1. Select a paired sample or upload compatible multi-band data.")
            st.write("2. Encode it with the ResNet18 baseline or trained contrastive CNN.")
            st.write("3. Search the target modality’s FAISS cosine index and inspect ranked matches.")
    if manifest:
        st.subheader("Local gallery status")
        for model_name in ("baseline", "contrastive"):
            with st.container(border=True):
                st.markdown(f"**{'ImageNet ResNet18 baseline' if model_name == 'baseline' else 'Trained contrastive CNN'}**")
                cols = st.columns(3)
                for col, modality in zip(cols, MODALITIES):
                    count = indexed_count(model_name, modality)
                    col.metric(modality.title(), f"{count:,}" if count is not None else "Not built")

elif page == "Image retrieval":
    st.title("Image retrieval", icon=":material/search:")
    candidates = [row for row in load_manifest() if row["split"] == "test"]
    if using_deployment_demo():
        render_demo_retrieval(candidates)
        st.stop()
    if not candidates:
        st.info("Prepare the local dataset first: python -m scripts.prepare_data")
        st.stop()

    control_cols = st.columns(4)
    query_modality = control_cols[0].selectbox("Query modality", MODALITIES)
    target_modality = control_cols[1].selectbox("Target modality", MODALITIES)
    model_name = control_cols[2].selectbox(
        "Model", ["contrastive", "baseline"],
        format_func=lambda name: "Trained contrastive CNN" if name == "contrastive" else "ImageNet ResNet18",
    )
    top_k = control_cols[3].segmented_control("Results", [5, 10], default=5)
    candidates = [row for row in load_manifest() if row["split"] == "test"]
    if not candidates:
        st.info("Prepare the local dataset first: python -m scripts.prepare_data")
    else:
        sample_query = st.text_input("Find a test sample", placeholder="Type sample ID or class name")
        matches = [row for row in candidates
                   if sample_query.lower() in f'{row["sample_id"]} {row["class_name"]}'.lower()][:500]
        if not matches:
            st.info("No test samples match that search.")
            st.stop()
        selected = st.selectbox(
            "Dataset sample",
            range(len(matches)),
            format_func=lambda i: f'{matches[i]["sample_id"]} · {matches[i]["class_name"]}',
        )
        upload = st.file_uploader(
            "Or upload compatible multi-band data (.npy, .npz, or GeoTIFF)",
            type=["npy", "npz", "tif", "tiff"],
        )
        row = matches[selected]
        sen1, sen2 = read_pair(row)
        known_label, sample_id = row["label"], row["sample_id"]
        if upload is not None:
            try:
                if upload.name.lower().endswith(".npz"):
                    with np.load(upload) as bundle:
                        source = bundle["sen1" if query_modality == "sar" else "sen2"]
                elif upload.name.lower().endswith(".npy"):
                    source = np.load(upload)
                else:
                    import rasterio
                    with rasterio.MemoryFile(upload.getvalue()) as memory:
                        source = memory.open().read().transpose(1, 2, 0)
                expected = 8 if query_modality == "sar" else 10
                if source.ndim != 3 or source.shape[-1] != expected:
                    raise ValueError(f"{query_modality.title()} upload must have H×W×{expected} channels.")
                known_label, sample_id = None, None
            except (ValueError, OSError, KeyError, TypeError) as exc:
                st.error(f"Could not read compatible upload: {exc}")
                st.stop()
        else:
            source = sen1 if query_modality == "sar" else sen2

        try:
            embedding, embedding_seconds = encode(preprocess(source, query_modality, model_name), query_modality, model_name)
            index, metadata = get_index(model_name, target_modality)
            search_started = time.perf_counter()
            results = search(index, metadata, embedding, top_k or 5,
                             sample_id if query_modality == target_modality else None)
            search_seconds = time.perf_counter() - search_started
            query_col, results_col = st.columns([1, 3])
            with query_col:
                st.subheader("Query")
                show_sample(source, query_modality, f"{query_modality.title()} query")
                if known_label is not None:
                    st.caption(f"LCZ class: {CLASS_NAMES[known_label]}")
            with results_col:
                st.subheader("Ranked matches")
                st.caption(
                    f"Embedding {embedding_seconds * 1000:.1f} ms · Search {search_seconds * 1000:.1f} ms · "
                    f"End to end {(embedding_seconds + search_seconds) * 1000:.1f} ms"
                )
                if not results:
                    st.info("No indexed matches are available for this modality.")
                for start in range(0, len(results), 5):
                    tiles = st.columns(min(5, len(results) - start))
                    for offset, result in enumerate(results[start:start + 5]):
                        pos = start + offset
                        s1, s2 = read_pair({"source": result["source"], "index": result["sample_index"]})
                        with tiles[offset]:
                            show_sample(s1 if target_modality == "sar" else s2, target_modality,
                                        f"Rank {pos + 1} · {result['class_name']}")
                            st.metric("Cosine similarity", f"{result['similarity']:.4f}")
                            if known_label is not None:
                                st.caption("Same LCZ class" if result["label"] == known_label else "Different LCZ class")
            LOGGER.info(json.dumps({
                "query_modality": query_modality, "target_modality": target_modality,
                "model": model_name, "latency_seconds": embedding_seconds + search_seconds, "status": "success",
            }))
        except Exception as exc:
            LOGGER.exception("retrieval failed")
            st.error(str(exc))
            LOGGER.info(json.dumps({
                "query_modality": query_modality, "target_modality": target_modality,
                "model": model_name, "status": "failure",
            }))

elif page == "Dataset explorer":
    st.title("Dataset explorer", icon=":material/travel_explore:")
    manifest = load_manifest()
    if not manifest:
        st.info("Dataset manifest not found. Run python -m scripts.prepare_data.")
    else:
        frame = pd.DataFrame(manifest)
        counts = frame.groupby("split").size()
        distribution = frame.groupby(["split", "class_name"]).size().rename("samples").reset_index()
        count_columns = st.columns(max(1, len(counts)))
        for column, (split, count) in zip(count_columns, counts.items()):
            column.metric(split.title(), f"{count:,} samples")
        st.subheader("Class distribution")
        chosen_split = st.selectbox("Split", sorted(distribution["split"].unique()))
        split_rows = distribution[distribution["split"] == chosen_split]
        largest_class = max(int(split_rows["samples"].max()), 1)
        for _, item in split_rows.iterrows():
            st.caption(f"{item['class_name']} · {int(item['samples']):,}")
            st.progress(round(int(item["samples"]) / largest_class * 100))
        st.subheader("Paired sensor previews")
        options = [row for row in manifest if row["split"] in ("train", "validation", "test")]
        selected = st.selectbox(
            "Sample",
            range(min(200, len(options))),
            format_func=lambda i: f'{options[i]["split"]} · {options[i]["sample_id"]} · {options[i]["class_name"]}',
        )
        sen1, sen2 = read_pair(options[selected])
        cols = st.columns(3)
        with cols[0]:
            show_sample(sen2, "optical", "Sentinel-2 RGB B04/B03/B02")
        with cols[1]:
            show_sample(sen1, "sar", "Sentinel-1 VV/VH intensity")
        with cols[2]:
            show_sample(sen2, "multispectral", "Sentinel-2 false color")
        st.caption("Display scaling is separate from model preprocessing.")

elif page == "Model performance":
    st.title("Model performance", icon=":material/monitoring:")
    result_path = ARTIFACTS / "metrics" / "evaluation_results.csv"
    if not result_path.exists():
        st.info("No evaluation report is available. Run python -m src.evaluate after training.")
    else:
        frame = pd.read_csv(result_path)
        metadata_path = ARTIFACTS / "metrics" / "evaluation_metadata.json"
        if metadata_path.exists():
            meta = json.loads(metadata_path.read_text(encoding="utf-8"))
            if meta.get("query_count", 0) < 24188:
                st.warning(
                    f"Sampled held-out evaluation on {meta['query_count']:,} queries. The full test split contains 24,188 records.",
                    icon=":material/info:",
                )
        detail = frame[~frame["direction"].str.startswith("aggregate")]
        st.subheader("F1@5 by retrieval direction")
        render_progress_groups(detail, "f1@5")
        st.subheader("Precision, recall, F1, and mAP at K")
        render_html_table(detail[[
            "direction", "model", "precision@5", "recall@5", "f1@5", "map@5",
            "precision@10", "recall@10", "f1@10", "map@10",
        ]])
        st.subheader("End-to-end latency")
        render_progress_groups(detail, "average_end_to_end_seconds")
        history_path = ARTIFACTS / "models" / "training_history.json"
        if using_deployment_demo() and not history_path.exists():
            history_path = ROOT / "data/demo/models/training_history.json"
        if history_path.exists():
            st.subheader("Training history")
            history = pd.DataFrame(json.loads(history_path.read_text(encoding="utf-8")))
            render_html_table(history)

else:
    st.title("MLOps overview", icon=":material/account_tree:")
    summary_path = DATA_PROCESSED / "split_summary.json"
    manifest_status = "ready" if (DATA_PROCESSED / "manifest.jsonl").exists() else "demo ready" if using_deployment_demo() else "missing"
    checkpoint_available = (ARTIFACTS / "models/contrastive_cnn.pt").exists() or (ROOT / "data/demo/models/contrastive_cnn.pt").exists()
    st.write(f"Dataset: So2Sat-LCZ42 v4 · manifest {manifest_status}")
    st.write(f"Contrastive checkpoint: {'available' if checkpoint_available else 'not trained'}")
    history_available = (ARTIFACTS / "models/training_history.json").exists() or (ROOT / "data/demo/models/training_history.json").exists()
    st.write(f"Training history: {'available' if history_available else 'not available'}")
    st.write(f"Evaluation: {'available' if (ARTIFACTS / 'metrics/evaluation_results.json').exists() else 'not available'}")
    st.write(f"DVC pipeline: {'configured' if (ROOT / 'dvc.yaml').exists() else 'missing'}")
    st.write(f"MLflow local database: {'available' if (ROOT / 'mlflow.db').exists() else 'no local runs yet'}")
    if summary_path.exists():
        if using_deployment_demo():
            _, demo_metadata = get_demo_gallery("contrastive", "optical")
            st.info(f"Cloud retrieval uses the packaged {len(demo_metadata):,}-sample So2Sat test subset; the split summary below describes the full local experiment.")
        st.json(json.loads(summary_path.read_text(encoding="utf-8")))
