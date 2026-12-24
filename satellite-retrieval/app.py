"""TerraMatch dashboard for paired satellite image retrieval."""

from __future__ import annotations

import json
import logging
import time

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
    read_demo_image,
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
    if not path.exists():
        return []
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line]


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
    if not path.exists():
        return None
    try:
        return len(json.loads(path.read_text(encoding="utf-8")))
    except (OSError, json.JSONDecodeError):
        return None


def read_pair(row):
    import h5py

    with h5py.File(row["source"], "r", swmr=True) as handle:
        return handle["sen1"][row["index"]], handle["sen2"][row["index"]]


@st.cache_resource(show_spinner=False)
def get_demo_gallery(modality):
    return load_demo_gallery(modality)


@st.cache_data(show_spinner=False)
def get_demo_image(filepath, modality):
    return read_demo_image(filepath, modality)


def render_demo_retrieval():
    st.info(
        "This deployment is using the bundled synthetic 40-pair gallery. "
        "It demonstrates optical/SAR retrieval without downloading the full So2Sat dataset."
    )
    controls = st.columns(3)
    query_modality = controls[0].selectbox("Query sensor", ("optical", "sar"))
    target_modality = controls[1].selectbox("Find matches in", ("sar", "optical"))
    top_k = controls[2].segmented_control("Results", [5, 10], default=5)

    _, query_metadata = get_demo_gallery(query_modality)
    selected = st.selectbox(
        "Synthetic sample",
        range(len(query_metadata)),
        format_func=lambda i: f"{query_metadata[i]['class_name']} · {query_metadata[i]['sample_id']}",
    )
    results = search_demo(query_modality, selected, target_modality, top_k or 5)

    query_col, result_col = st.columns([1, 3])
    with query_col:
        st.subheader("Query")
        st.image(
            get_demo_image(query_metadata[selected]["source"], query_modality),
            caption=f"{query_modality.title()} · {query_metadata[selected]['class_name']}",
            width="stretch",
        )
    with result_col:
        st.subheader("Ranked matches")
        st.caption("Precomputed ResNet18 features · synthetic demonstration data")
        tiles = st.columns(min(5, len(results))) if results else []
        for position, result in enumerate(results):
            with tiles[position % len(tiles)]:
                st.image(
                    get_demo_image(result["source"], target_modality),
                    caption=f"Rank {position + 1} · {result['class_name']}",
                    width="stretch",
                )
                st.metric("Cosine similarity", f"{result['similarity']:.4f}")

    st.caption("Upload and three-sensor search need the full So2Sat data and model artifacts.")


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
    if not manifest and demo_gallery_available():
        _, demo_metadata = get_demo_gallery("optical")
        cols = st.columns(4)
        cols[0].metric("Gallery", "Ready")
        cols[1].metric("Synthetic pairs", f"{len(demo_metadata):,}")
        cols[2].metric("Sensors", "2")
        cols[3].metric("Search", "Ready")
        st.info("This deployment starts in demo mode with a small synthetic gallery. Full So2Sat data can be added for the complete three-sensor workflow.")
    else:
        counts = pd.Series([row["split"] for row in manifest]).value_counts() if manifest else pd.Series(dtype=int)
        cols = st.columns(4)
        cols[0].metric("Validation source", f"{counts.get('train', 0) + counts.get('validation', 0):,}")
        cols[1].metric("Training partition", f"{counts.get('train', 0):,}")
        cols[2].metric("Held-out test", f"{counts.get('test', 0):,}")
        cols[3].metric("Modalities", "3")
    st.subheader("How retrieval works")
    with st.container(border=True):
        if not manifest and demo_gallery_available():
            st.write("1. Choose a synthetic optical or SAR sample.")
            st.write("2. Reuse its precomputed ResNet18 feature vector.")
            st.write("3. Search the other sensor’s FAISS gallery and inspect the ranked matches.")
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
    if not candidates:
        if demo_gallery_available():
            render_demo_retrieval()
        else:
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
        if demo_gallery_available():
            st.info("Showing the bundled synthetic gallery. The full dataset explorer appears when the So2Sat manifest is available.")
            _, optical_metadata = get_demo_gallery("optical")
            _, sar_metadata = get_demo_gallery("sar")
            selected = st.selectbox(
                "Sample",
                range(len(optical_metadata)),
                format_func=lambda i: f"{optical_metadata[i]['class_name']} · {optical_metadata[i]['sample_id']}",
            )
            sample_id = optical_metadata[selected]["sample_id"]
            sar_item = next(item for item in sar_metadata if item["sample_id"] == sample_id)
            left, right = st.columns(2)
            left.image(
                get_demo_image(optical_metadata[selected]["source"], "optical"),
                caption="Synthetic optical preview",
                width="stretch",
            )
            right.image(
                get_demo_image(sar_item["source"], "sar"),
                caption="Paired synthetic SAR preview",
                width="stretch",
            )
        else:
            st.info("Dataset manifest not found. Run python -m scripts.prepare_data.")
    else:
        frame = pd.DataFrame(manifest)
        counts = frame.groupby("split").size().rename("samples").to_frame()
        distribution = frame.groupby(["split", "class_name"]).size().rename("samples").reset_index()
        left, right = st.columns([1, 3])
        left.dataframe(counts, width="stretch")
        right.bar_chart(distribution.pivot(index="class_name", columns="split", values="samples").fillna(0))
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
            if meta.get("scope") == "smoke subset":
                st.warning(
                    f"Smoke evaluation on {meta['query_count']} held-out samples. Run the full evaluation before reporting benchmark performance.",
                    icon=":material/info:",
                )
        detail = frame[~frame["direction"].str.startswith("aggregate")]
        st.subheader("F1@5 by retrieval direction")
        st.bar_chart(detail.pivot(index="direction", columns="model", values="f1@5"))
        st.subheader("Precision, recall, and mAP@10")
        st.dataframe(
            detail[["direction", "model", "precision@10", "recall@10", "map@10"]],
            width="stretch",
            hide_index=True,
        )
        st.subheader("End-to-end latency")
        st.bar_chart(detail.pivot(index="direction", columns="model", values="average_end_to_end_seconds"))
        history_path = ARTIFACTS / "models" / "training_history.json"
        if history_path.exists():
            st.subheader("Training history")
            st.line_chart(pd.DataFrame(json.loads(history_path.read_text(encoding="utf-8"))).set_index("epoch"))

else:
    st.title("MLOps overview", icon=":material/account_tree:")
    summary_path = DATA_PROCESSED / "split_summary.json"
    st.write(f"Dataset: So2Sat-LCZ42 v4 · manifest {'ready' if (DATA_PROCESSED / 'manifest.jsonl').exists() else 'missing'}")
    st.write(f"Contrastive checkpoint: {'available' if (ARTIFACTS / 'models/contrastive_cnn.pt').exists() else 'not trained'}")
    st.write(f"Training history: {'available' if (ARTIFACTS / 'models/training_history.json').exists() else 'not available'}")
    st.write(f"Evaluation: {'available' if (ARTIFACTS / 'metrics/evaluation_results.json').exists() else 'not available'}")
    st.write(f"DVC pipeline: {'configured' if (ROOT / 'dvc.yaml').exists() else 'missing'}")
    st.write(f"MLflow local database: {'available' if (ROOT / 'mlflow.db').exists() else 'no local runs yet'}")
    if summary_path.exists():
        st.json(json.loads(summary_path.read_text(encoding="utf-8")))
