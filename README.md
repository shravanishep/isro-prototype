# TerraMatch — Cross-Modal Satellite Image Retrieval

TerraMatch is an educational machine-learning and MLOps project for Problem Statement 11 of the ISRO Bharatiya Antariksh Hackathon 2026. It retrieves semantically similar 32×32 satellite patches across Sentinel-1 SAR and Sentinel-2 optical/multispectral inputs.

## Models

The updated implementation is on `terramatch-v2` and is mirrored to `main` for the Streamlit Community Cloud deployment. Local So2Sat archives are not committed.

1. **ResNet18 baseline:** ImageNet-pretrained ResNet18 with its classifier removed, producing L2-normalized 512-dimensional features. SAR is represented by VV, VH, and their mean; multispectral is compressed to RGB. This baseline has no task-specific contrastive training.
2. **Contrastive CNN:** Small, modality-specific CNNs for optical RGB (3 channels), SAR VV/VH (2 channels), and Sentinel-2 multispectral (10 channels), projecting to a shared normalized 128-dimensional space. Paired patches are positives; same-label non-pairs are masked from InfoNCE negatives.

Source and dashboard are under [satellite-retrieval](satellite-retrieval/). See its DEVELOPMENT_GUIDE.md for interview explanations.

## Dataset and split

Use [So2Sat LCZ42 version 4](https://huggingface.co/datasets/zhu-xlab/So2Sat-LCZ42/tree/main/v4). Put validation.h5.gz and testing.h5.gz in satellite-retrieval/data/raw/. The 16 GB training.h5.gz is optional and not downloaded or required.

Each file has sen1 shaped N×32×32×8, sen2 shaped N×32×32×10, and label shaped N×17 one-hot. Sentinel-2 channels are B02, B03, B04, B05, B06, B07, B08, B8A, B11, B12. RGB is B04/B03/B02. Sentinel-1 channels 5 and 6 (1-based) are Lee-filtered VH and VV intensity. Complex channels are not treated as RGB.

This experiment stratifies a random 80/20 split of the provided validation file with seed 42. The provided test file remains held out. This is a custom experimental split, not the authors’ original protocol. No geographic metadata is assumed, so geographic leakage is possible. Test data are not used for normalization or training decisions.

Citation: Zhu et al., “So2Sat LCZ42: A Benchmark Data Set for the Classification of Global Local Climate Zones,” IEEE Geoscience and Remote Sensing Magazine, 2020, DOI [10.1109/MGRS.2020.2964708](https://doi.org/10.1109/MGRS.2020.2964708).

## Install and prepare

From the repository root:

    cd satellite-retrieval
    py -3.11 -m venv .venv
    .\.venv\Scripts\Activate.ps1
    python -m pip install -r requirements-dev.txt
    python -m scripts.prepare_data

Preparation checks disk space, extracts beside the original archives, validates schema/counts, and writes the manifest. Original archives are kept.

## Train, index, evaluate, launch

    # Small smoke-training run
    python -m src.train --max-samples 512 --epochs 1 --batch-size 16

    # Full training: up to 8 epochs with early stopping
    python -m src.train --epochs 8 --batch-size 32 --learning-rate 0.001 --weight-decay 0.0001 --temperature 0.1 --patience 3 --seed 42

    # Build test-gallery indexes
    python -m src.build_index --model contrastive --split test
    python -m src.build_index --model baseline --split test

    # Full test evaluation or a 1,000-query held-out sample
    python -m src.evaluate
    python -m src.evaluate --max-test-samples 1000
    streamlit run app.py

## Deploy on Streamlit Community Cloud

Choose branch `main` (or `terramatch-v2`) and main file `satellite-retrieval/app.py`. The app uses its nearby lightweight `requirements.txt` and opens with a 500-record So2Sat-LCZ42 v4 test subset and precomputed FAISS indexes. The full 24,188-record test gallery and training archives stay in the local MLOps workspace.

All seven directions are supported: Optical→Optical, SAR→SAR, Multispectral→Multispectral, Optical→SAR, SAR→Optical, Optical→Multispectral, and Multispectral→Optical. Same-modal search excludes the query sample. Cross-modal search includes its paired counterpart; relevance is matching LCZ class, not sample identity. Cosine similarity is not a probability.

Recall divides by all relevant labels in the gallery. AP@K divides the sum of precision at relevant ranks up to K by min(relevant gallery count, K). Evaluation records per-query embedding, FAISS search, and end-to-end latency.

### Completed training and sampled evaluation

The contrastive model trained on all 19,295 training pairs and validated on 4,824 pairs for 8 epochs on CPU. It used AdamW (learning rate 0.001, weight decay 0.0001), batch size 32, temperature 0.1, seed 42, and patience 3. Best validation loss was 0.67125 at epoch 7; training took 1,061.7 seconds.

The held-out comparison below uses 1,000 queries from `testing.h5` and a 1,000-record gallery. It covers all seven directions and is a sampled evaluation, not a full 24,188-query benchmark:

| Model | Same-modal mean F1@5 | Cross-modal mean F1@5 | Same-modal mean F1@10 | Cross-modal mean F1@10 |
|---|---:|---:|---:|---:|
| ResNet18 baseline | 0.0425 | 0.0436 | 0.0738 | 0.0684 |
| Contrastive CNN | 0.0803 | 0.0739 | 0.1334 | 0.1251 |

On this sample, the contrastive encoder improved average F1 over the baseline for both same-modal and cross-modal retrieval. Full results and latency are in `satellite-retrieval/artifacts/metrics/`.

## MLOps

The DVC pipeline has prepare, train, index, and evaluate stages. From satellite-retrieval:

    dvc init
    dvc remote add -d local .dvc-storage
    dvc add data/raw/validation.h5.gz data/raw/testing.h5.gz
    dvc repro

DVC uses the existing Git repository; do not initialize Git inside satellite-retrieval. The example remote is local only and must be shared/configured separately for another machine.

Training logs real losses and parameters to local MLflow when installed. Launch with:

    mlflow ui --backend-store-uri sqlite:///mlflow.db

Run tests and lint with pytest -q and ruff check src tests. CI uses small generated fixtures and does not download So2Sat or train.

For CPU Docker deployment, run docker compose up --build from satellite-retrieval. Data and artifacts are mounted as volumes.

## Artifacts and limitations

The split manifest, training curves, metrics, and plots are checked in with this run. The Streamlit Cloud app packages 500 real test pairs and their baseline/contrastive indexes; benchmark numbers above use 1,000 held-out queries. A full 24,188-query evaluation is still available with `python -m src.evaluate`.

Known limitations: custom validation split; possible geographic leakage; 32×32 source resolution; simple InfoNCE objective; compatible multi-band input required for uploads.
