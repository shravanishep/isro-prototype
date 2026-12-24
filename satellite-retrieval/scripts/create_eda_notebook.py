"""Create and execute the real-data EDA notebook after local data preparation."""

import base64
from contextlib import redirect_stdout
from io import BytesIO, StringIO
from pathlib import Path

import matplotlib
import nbformat

matplotlib.use("Agg")
import matplotlib.pyplot as plt

NOTEBOOK = Path(__file__).resolve().parents[1] / "notebooks" / "dataset_eda.ipynb"

cells = [
    nbformat.v4.new_markdown_cell("# TerraMatch dataset EDA\n\nExecuted against the local So2Sat LCZ42 v4 validation and testing files. The 16 GB training archive is not required."),
    nbformat.v4.new_code_cell("""from pathlib import Path
import json, sys
import h5py
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
sys.path.insert(0, str(Path.cwd()))
from src.config import CLASS_NAMES, DATA_PROCESSED, DATA_RAW
from src.dataset import create_manifest, prepare_sources
from src.preprocess import display_rgb, display_sar, preprocess_optical, preprocess_sar, preprocess_multispectral
sns.set_theme(style="whitegrid")"""),
    nbformat.v4.new_markdown_cell("## File structure and split counts\n\nArchives are expanded without deleting the originals. Counts below are read from HDF5 datasets."),
    nbformat.v4.new_code_cell("""paths, schema = prepare_sources()
for name, report in schema.items():
    print(name, report)
manifest_path = create_manifest(paths)
manifest = pd.read_json(manifest_path, lines=True)
print("\\nSplit counts:")
display(manifest.groupby("split").size().rename("samples").to_frame())"""),
    nbformat.v4.new_markdown_cell("## Class balance\n\nThe labels are 17-way one-hot vectors. This chart uses the actual labels, not file names."),
    nbformat.v4.new_code_cell("""distribution = manifest.groupby(["split", "class_name"]).size().rename("samples").reset_index()
plt.figure(figsize=(15, 6))
sns.barplot(data=distribution, x="class_name", y="samples", hue="split")
plt.xticks(rotation=70, ha="right")
plt.title("LCZ class counts by split")
plt.tight_layout()
plt.show()
display(distribution.pivot(index="class_name", columns="split", values="samples").fillna(0).astype(int))"""),
    nbformat.v4.new_markdown_cell("## Shapes, finite values, ranges, and intensity distributions\n\nShapes and sample counts use the complete files. Numeric range and non-finite checks use a reproducible first-128-sample scan per file to keep this notebook practical on a CPU laptop. Sentinel-2 stores reflectance; Sentinel-1 includes complex components plus Lee-filtered intensity channels."),
    nbformat.v4.new_code_cell("""scan = {}
for split, path in paths.items():
    with h5py.File(path, "r") as h:
        record = {"samples": h["label"].shape[0]}
        for key in ("sen1", "sen2", "label"):
            record[key + "_shape"] = h[key].shape
        for key in ("sen1", "sen2"):
            finite, total, minimum, maximum = 0, 0, np.inf, -np.inf
            scanned = min(128, h[key].shape[0])
            for start in range(0, scanned, 256):
                batch = np.asarray(h[key][start:start+256])
                finite += int(np.isfinite(batch).sum()); total += batch.size
                minimum = min(minimum, float(np.nanmin(batch))); maximum = max(maximum, float(np.nanmax(batch)))
            record[key + "_scan_samples"] = scanned
            record[key + "_finite_fraction"] = finite / total
            record[key + "_min"] = minimum; record[key + "_max"] = maximum
        scan[split] = record
display(pd.DataFrame(scan).T)"""),
    nbformat.v4.new_code_cell("""path = paths["validation"]
with h5py.File(path, "r") as h:
    chosen = [0, 1, 2]
    fig, axes = plt.subplots(len(chosen), 3, figsize=(10, 3.5 * len(chosen)))
    for row_i, i in enumerate(chosen):
        s1, s2 = np.asarray(h["sen1"][i]), np.asarray(h["sen2"][i])
        axes[row_i, 0].imshow(display_rgb(s2)); axes[row_i, 0].set_title(f"Sample {i}: Sentinel-2 RGB")
        axes[row_i, 1].imshow(display_sar(s1)); axes[row_i, 1].set_title("Paired SAR VV/VH intensity")
        axes[row_i, 2].imshow(np.clip(s2[..., [6, 3, 1]] / .35, 0, 1)); axes[row_i, 2].set_title("False color B08/B05/B03")
        for ax in axes[row_i]: ax.axis("off")
    plt.tight_layout()
    plt.show()"""),
    nbformat.v4.new_markdown_cell("## Preprocessing before and after\n\nThe left panels show reflectance/intensity visualization. The right panels show the standardized channel values supplied to the model. Display scaling is separate from model preprocessing."),
    nbformat.v4.new_code_cell("""with h5py.File(paths["validation"], "r") as h:
    s1, s2 = np.asarray(h["sen1"][0]), np.asarray(h["sen2"][0])
    rgb_input = display_rgb(s2)
    rgb_model = preprocess_optical(s2)
    sar_input = display_sar(s1)
    sar_model = preprocess_sar(s1)
fig, axes = plt.subplots(2, 3, figsize=(11, 7))
axes[0, 0].imshow(rgb_input); axes[0, 0].set_title("Optical before: display RGB")
axes[0, 1].imshow(np.moveaxis(rgb_model, 0, -1) * .12 + .5); axes[0, 1].set_title("Optical after: standardized RGB")
axes[0, 2].hist(rgb_model.ravel(), bins=40); axes[0, 2].set_title("Optical model-input distribution")
axes[1, 0].imshow(sar_input); axes[1, 0].set_title("SAR before: intensity false color")
sar_model_rgb = np.stack([sar_model[0], sar_model[1], (sar_model[0] + sar_model[1]) / 2], axis=-1)
axes[1, 1].imshow(np.clip(sar_model_rgb * .12 + .5, 0, 1)); axes[1, 1].set_title("SAR after: log + standardization")
axes[1, 2].hist(sar_model.ravel(), bins=40); axes[1, 2].set_title("SAR model-input distribution")
for ax in axes.flat: ax.axis("off") if ax not in (axes[0, 2], axes[1, 2]) else None
plt.tight_layout(); plt.show()
print("Multispectral model input shape:", preprocess_multispectral(s2).shape)"""),
    nbformat.v4.new_markdown_cell("## Split distribution and limitations\n\nTraining and validation come from a stratified random split of the original validation file. The original test file stays separate. This is an experimental convenience split; city-level separation is not claimed because the optional geographic metadata is not used here.")
]

notebook = nbformat.v4.new_notebook(cells=cells, metadata={"kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"}})
NOTEBOOK.parent.mkdir(parents=True, exist_ok=True)
namespace = {"__name__": "__main__", "display": lambda value: print(value.to_string())}
for cell in notebook.cells:
    if cell.cell_type != "code":
        continue
    cell.execution_count = 1
    output = StringIO()
    with redirect_stdout(output):
        exec(compile(cell.source, str(NOTEBOOK), "exec"), namespace)  # noqa: S102
    cell.outputs = []
    if output.getvalue():
        cell.outputs.append(nbformat.v4.new_output("stream", name="stdout", text=output.getvalue()))
    for figure_id in plt.get_fignums():
        figure = plt.figure(figure_id)
        image = BytesIO()
        figure.savefig(image, format="png", dpi=120, bbox_inches="tight")
        cell.outputs.append(nbformat.v4.new_output("display_data", data={"image/png": base64.b64encode(image.getvalue()).decode("ascii")}, metadata={}))
        plt.close(figure)
nbformat.write(notebook, NOTEBOOK)
print(f"Executed notebook saved to {NOTEBOOK}")
