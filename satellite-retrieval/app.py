"""Streamlit application for the satellite retrieval prototype.

This module provides a clean prototype UI for uploading an optical or SAR
image, embedding it, and retrieving similar tiles from the opposite modality.
"""

import json
import os
import runpy
import tempfile
from pathlib import Path

import numpy as np
import rasterio
import streamlit as st
from PIL import Image

from src.config import IMG_SIZE
from src.embed import embed_array
from src.preprocess import load_optical_tensor, load_sar_tensor
from src.search import generate_explanation, search


st.set_page_config(
    page_title="Cross-Modal Satellite Retrieval",
    page_icon="🛰️",
    layout="wide",
)


OPTICAL_META_PATH = os.path.join("data", "index", "optical_meta.json")
SAR_META_PATH = os.path.join("data", "index", "sar_meta.json")
INDEX_DIR = os.path.join("data", "index")


def _bootstrap_demo_assets() -> None:
    """Generate the synthetic dataset and build indexes if they are missing."""

    if os.path.exists(OPTICAL_META_PATH) and os.path.exists(SAR_META_PATH):
        return

    os.makedirs(INDEX_DIR, exist_ok=True)
    os.makedirs(os.path.join("data", "optical"), exist_ok=True)
    os.makedirs(os.path.join("data", "sar"), exist_ok=True)

    runpy.run_module("scripts.generate_dummy_data", run_name="__main__")
    runpy.run_module("src.build_index", run_name="__main__")


_bootstrap_demo_assets()


def _load_meta(meta_path: str) -> list[dict]:
    try:
        with open(meta_path, "r", encoding="utf-8") as handle:
            data = json.load(handle)
        if isinstance(data, list):
            return data
    except Exception:
        return []
    return []


def _load_meta_count(meta_path: str) -> int:
    return len(_load_meta(meta_path))


def _extract_land_class(name: str) -> str | None:
    stem = Path(name).stem.lower()
    parts = stem.split("_")
    if not parts:
        return None
    first = parts[0]
    if not first:
        return None
    return first


def _safe_div(numerator: float, denominator: float) -> float:
    if denominator == 0:
        return 0.0
    return numerator / denominator


def _compute_retrieval_scores(results: list[dict], query_name: str, target_modality: str) -> tuple[int, float | None, float | None]:
    n = len(results)
    if n == 0:
        return 0, None, None

    query_class = _extract_land_class(query_name)
    if query_class is None:
        return n, None, None

    meta_path = SAR_META_PATH if target_modality == "sar" else OPTICAL_META_PATH
    target_meta = _load_meta(meta_path)

    relevant_total = 0
    for item in target_meta:
        tile_name = str(item.get("tile_name", ""))
        item_class = _extract_land_class(tile_name)
        if item_class == query_class:
            relevant_total += 1

    if relevant_total == 0:
        return n, None, None

    relevant_seen = 0
    ap_sum = 0.0
    for rank, item in enumerate(results, start=1):
        item_class = _extract_land_class(str(item.get("tile_name", "")))
        if item_class == query_class:
            relevant_seen += 1
            ap_sum += _safe_div(relevant_seen, rank)

    precision_at_n = _safe_div(relevant_seen, n)
    recall_at_n = _safe_div(relevant_seen, relevant_total)
    f1_at_n = _safe_div(2.0 * precision_at_n * recall_at_n, precision_at_n + recall_at_n)
    map_score = _safe_div(ap_sum, relevant_total)

    return n, f1_at_n, map_score


def _score_text(value: float | None) -> str:
    if value is None:
        return "N/A"
    return f"{value:.3f}"


def _similarity_badge(similarity: float) -> str:
    if similarity >= 0.7:
        bg = "rgba(34, 197, 94, 0.18)"
        border = "rgba(34, 197, 94, 0.45)"
        text = "#86efac"
        label = "High"
    elif similarity >= 0.4:
        bg = "rgba(250, 204, 21, 0.18)"
        border = "rgba(250, 204, 21, 0.45)"
        text = "#fde047"
        label = "Medium"
    else:
        bg = "rgba(148, 163, 184, 0.18)"
        border = "rgba(148, 163, 184, 0.45)"
        text = "#cbd5e1"
        label = "Low"

    return (
        f"<span style='display:inline-block;padding:0.14rem 0.50rem;border-radius:999px;"
        f"background:{bg};border:1px solid {border};color:{text};font-size:0.74rem;font-weight:700;'>"
        f"{label} {similarity:.4f}</span>"
    )


def tif_to_display_image(filepath: str) -> Image.Image:
    """Convert an image file into a displayable PIL image."""

    with rasterio.open(filepath) as dataset:
        if dataset.count >= 3:
            array = dataset.read([1, 2, 3])
        else:
            first_band = dataset.read(1)
            array = np.stack([first_band, first_band, first_band], axis=0)

    array = np.asarray(array, dtype=np.float32)
    if array.ndim == 2:
        array = np.stack([array, array, array], axis=0)

    channels = []
    for band in array[:3]:
        band_min = float(np.min(band))
        band_max = float(np.max(band))
        normalized = (band - band_min) / (band_max - band_min + 1e-8)
        channels.append((normalized * 255.0).clip(0, 255).astype(np.uint8))

    rgb = np.stack(channels, axis=-1)
    return Image.fromarray(rgb)


st.markdown(
    """
    <style>
        .main .block-container {
            padding-top: 2.0rem;
            padding-bottom: 2.5rem;
            max-width: 1300px;
        }

        .stApp {
            background-color: #0a0e17;
            color: #e6e6e6;
        }

        .stSidebar {
            background-color: #101625;
            border-right: 1px solid rgba(255,255,255,0.08);
        }

        h1, h2, h3 {
            color: #f7f7f7;
            border-bottom: 1px solid rgba(255,153,51,0.45);
            padding-bottom: 0.3rem;
        }

        .subtitle {
            color: #9ba6bd;
            margin-top: -0.35rem;
            margin-bottom: 0.9rem;
        }

        .panel {
            background: #131826;
            border: 1px solid rgba(255,255,255,0.10);
            border-radius: 12px;
            padding: 0.85rem;
            margin-bottom: 0.8rem;
        }

        .upload-shell {
            background: #131826;
            border: 1px solid rgba(255,255,255,0.12);
            border-radius: 12px;
            padding: 1.0rem;
            margin-top: 0.4rem;
            margin-bottom: 1.1rem;
        }

        .upload-shell .title {
            font-size: 0.96rem;
            font-weight: 700;
            color: #f0f3f8;
            margin-bottom: 0.25rem;
        }

        .upload-shell .hint {
            font-size: 0.82rem;
            color: #9ba6bd;
            margin-bottom: 0.55rem;
        }

        .score-box {
            background: #131826;
            border: 1px solid rgba(255,255,255,0.14);
            border-radius: 12px;
            padding: 0.6rem 0.7rem;
            margin-top: 0.3rem;
        }

        .score-row {
            display: flex;
            justify-content: space-between;
            align-items: center;
            padding: 0.28rem 0;
            border-bottom: 1px dashed rgba(255,255,255,0.12);
        }

        .score-row:last-child {
            border-bottom: none;
        }

        .score-label {
            color: #cbd5e1;
            font-size: 0.82rem;
            font-weight: 700;
        }

        .score-value {
            color: #f8fafc;
            font-size: 0.9rem;
            font-weight: 800;
        }

        .formula-box {
            background: #131826;
            border: 1px solid rgba(255,255,255,0.14);
            border-radius: 12px;
            padding: 0.45rem 0.6rem;
            margin-top: 0.45rem;
        }

        .note {
            color: #9ba6bd;
            font-size: 0.8rem;
            margin-top: 0.45rem;
        }

        div[data-testid="stMetric"] {
            background: #131826;
            border: 1px solid rgba(255,255,255,0.10);
            border-radius: 10px;
            padding: 0.55rem 0.75rem;
        }
    </style>
    """,
    unsafe_allow_html=True,
)


st.title("🛰️ Cross-Modal Satellite Image Retrieval")
st.markdown(
    "<div class='subtitle'>ISRO Hackathon Prototype • CROMA-inspired shared embedding retrieval</div>",
    unsafe_allow_html=True,
)

overview_col, status_col = st.columns([2.4, 1.6])
with overview_col:
    st.markdown(
        """
        <div class="panel">
            <b>Project:</b> ISRO TerraMatch Prototype<br>
            <b>Objective:</b> Given a query tile from one modality, retrieve semantically aligned tiles from the other modality.<br>
            <b>Current scope:</b> Fast offline prototype for demo and evaluation with class-aware synthetic data.
        </div>
        """,
        unsafe_allow_html=True,
    )
with status_col:
    st.markdown(
        """
        <div class="panel">
            <b>Prototype Mode:</b> Active<br>
            <b>Index Type:</b> FAISS IndexFlatIP<br>
            <b>Encoder:</b> ResNet18 (ImageNet init)
        </div>
        """,
        unsafe_allow_html=True,
    )

metric_columns = st.columns(3)
with metric_columns[0]:
    st.metric("Indexed Optical Tiles", _load_meta_count(OPTICAL_META_PATH))
with metric_columns[1]:
    st.metric("Indexed SAR Tiles", _load_meta_count(SAR_META_PATH))
with metric_columns[2]:
    st.metric("Embedding Dim", 512)


st.sidebar.header("Mission Controls")
query_label = st.sidebar.radio(
    "Select query source",
    ("Optical Sentinel-2 scene", "SAR Sentinel-1 scene"),
)
top_k = st.sidebar.slider("Number of matches", min_value=1, max_value=10, value=5)

with st.sidebar.expander("How scoring is shown", expanded=False):
    st.markdown(
        """
        - F1@n is computed over displayed results where n equals the number of shown matches.
        - mAP is computed from ranked relevance using class labels in metadata.
        - If class cannot be inferred from query name, score shows N/A.
        """
    )

with st.sidebar.expander("How this prototype maps to a real system", expanded=False):
    st.markdown(
        """
        1. In production, tile ingestion would run as a scheduled pipeline from Sentinel catalogs.
        2. Embeddings would be generated in batches on GPU and pushed to a scalable vector index service.
        3. Retrieval API would return top matches, geospatial metadata, and confidence metrics to analyst dashboards.
        4. Human feedback would be logged to improve ranking quality over time.
        """
    )

st.markdown("<div style='height: 0.35rem;'></div>", unsafe_allow_html=True)
upload_left, upload_center, upload_right = st.columns([1.1, 2.8, 1.1])
with upload_center:
    st.markdown(
        """
        <div class="upload-shell">
            <div class="title">Upload Query Image</div>
            <div class="hint">Supported formats: .tif, .tiff, .jpg, .jpeg, .png</div>
        </div>
        """,
        unsafe_allow_html=True,
    )
    uploaded_file = st.file_uploader(
        "",
        type=["tif", "tiff", "jpg", "jpeg", "png"],
        label_visibility="collapsed",
        key="main_upload",
    )


if uploaded_file is None:
    st.markdown(
        """
        <div class="panel" style="text-align:center; padding:2rem;">
            <div style="font-size:2.2rem; margin-bottom:0.4rem;">🛰️</div>
            <div style="font-size:1.05rem;">Upload a query tile from the sidebar to begin retrieval</div>
        </div>
        """,
        unsafe_allow_html=True,
    )
    st.markdown("<div style='height: 0.25rem;'></div>", unsafe_allow_html=True)
    info_left, info_right = st.columns(2)
    with info_left:
        st.markdown(
            """
            <div class="panel">
                <b>What happens after upload</b><br>
                The tile is normalized, embedded into a shared feature space, then matched against the opposite-modality index.
            </div>
            """,
            unsafe_allow_html=True,
        )
    with info_right:
        st.markdown(
            """
            <div class="panel">
                <b>Why this matters</b><br>
                Cross-modal retrieval helps analysts find SAR support for optical observations (and vice versa) when weather, time, or sensor gaps exist.
            </div>
            """,
            unsafe_allow_html=True,
        )
    st.markdown(
        """
        <div class="panel">
            <b>What a full project version would include</b><br>
            Catalog ingestion, cloud masking, geospatial indexing, temporal filtering, and analyst feedback loops for continuous ranking improvements.
        </div>
        """,
        unsafe_allow_html=True,
    )
else:
    temp_path = None
    try:
        upload_suffix = os.path.splitext(uploaded_file.name)[1].lower() or ".tif"
        with tempfile.NamedTemporaryFile(suffix=upload_suffix, delete=False) as temp_file:
            temp_file.write(uploaded_file.getbuffer())
            temp_path = temp_file.name

        if query_label.startswith("Optical"):
            query_tensor = load_optical_tensor(temp_path)
            target_modality = "sar"
            query_modality = "optical"
        else:
            query_tensor = load_sar_tensor(temp_path)
            target_modality = "optical"
            query_modality = "sar"

        query_embedding = embed_array(query_tensor)
        results = search(query_embedding, target_modality, top_k=top_k)

        layout_columns = st.columns([3, 7])
        with layout_columns[0]:
            st.subheader("Query Image")
            st.image(tif_to_display_image(temp_path), use_container_width=True)
            st.markdown(
                f"""
                <div class="panel">
                    <b>Query Type:</b> {query_label}<br>
                    <b>Input Size:</b> {IMG_SIZE} x {IMG_SIZE}<br>
                    <b>Target Index:</b> {target_modality.upper()}
                </div>
                """,
                unsafe_allow_html=True,
            )

        with layout_columns[1]:
            st.subheader("Retrieved Images")
            if results:
                results_col, score_col = st.columns([4.5, 1.5])

                with results_col:
                    grid_columns = st.columns(min(top_k, 5))
                    for index, result in enumerate(results):
                        with grid_columns[index % len(grid_columns)]:
                            st.image(tif_to_display_image(result["filepath"]), use_container_width=True)
                            st.markdown(
                                f"""
                                <div style="margin-top:0.22rem; margin-bottom:0.2rem; color:#d8dfee; font-size:0.84rem; font-weight:600;">
                                    {result['tile_name']}
                                </div>
                                <div style="margin-bottom:0.28rem;">{_similarity_badge(float(result['similarity']))}</div>
                                """,
                                unsafe_allow_html=True,
                            )

                with score_col:
                    n, f1_at_n, map_score = _compute_retrieval_scores(
                        results,
                        uploaded_file.name,
                        target_modality,
                    )
                    score_panel = (
                        "<div class='score-box'>"
                        f"<div class='score-row'><span class='score-label'>F1@{n}</span><span class='score-value'>{_score_text(f1_at_n)}</span></div>"
                        f"<div class='score-row'><span class='score-label'>mAP</span><span class='score-value'>{_score_text(map_score)}</span></div>"
                        "</div>"
                        "<div class='note'>F1@5 is shown when 5 results are displayed, F1@10 when 10 are displayed, and F1@n otherwise.</div>"
                    )
                    st.markdown(score_panel, unsafe_allow_html=True)
                    st.markdown("<div class='formula-box'>", unsafe_allow_html=True)
                    st.latex(r"F1@n = \frac{2 \cdot P@n \cdot R@n}{P@n + R@n}")
                    st.latex(r"mAP = \frac{1}{|R|}\sum_{k=1}^{n} P@k \cdot rel(k)")
                    st.markdown("</div>", unsafe_allow_html=True)

                st.markdown(
                    f"""
                    <div class="panel" style="border-left:4px solid #FF9933;">
                        {generate_explanation(query_modality, target_modality, results[0])}
                    </div>
                    """,
                    unsafe_allow_html=True,
                )

                prod_cols = st.columns(2)
                with prod_cols[0]:
                    st.markdown(
                        """
                        <div class="panel">
                            <b>How this would scale in a deployment</b><br>
                            In a real stack, this retrieval call would be served through an API backed by continuously refreshed embeddings and indexed by region/time.
                        </div>
                        """,
                        unsafe_allow_html=True,
                    )
                with prod_cols[1]:
                    st.markdown(
                        """
                        <div class="panel">
                            <b>Analyst-facing output</b><br>
                            Top matches, score panel, and short explanation together form a quick triage view before deeper geospatial validation.
                        </div>
                        """,
                        unsafe_allow_html=True,
                    )
                st.markdown(
                    """
                    <div class="panel">
                        <b>Hackathon note</b><br>
                        This interface is intentionally lightweight: easy to explain in a demo, easy to extend into an operational retrieval workflow.
                    </div>
                    """,
                    unsafe_allow_html=True,
                )
            else:
                st.warning("No retrieval results were returned.")
    except Exception as exc:
        st.error(str(exc))
    finally:
        if temp_path and os.path.exists(temp_path):
            try:
                os.remove(temp_path)
            except OSError:
                pass