# TerraMatch application

This folder contains the Python package, Streamlit dashboard, DVC pipeline, and tests. Start at the [repository README](../README.md) for dataset setup, commands, evaluation methodology, and the project overview.

## Streamlit Community Cloud

Deploy the `terramatch-v2` branch with `satellite-retrieval/app.py` as the main file. The adjacent `requirements.txt` contains the lightweight app dependencies. A fresh deployment uses the bundled synthetic 40-pair optical/SAR gallery, so retrieval works without downloading the multi-gigabyte So2Sat archives.

The full three-modality workflow, multi-band uploads, and trained contrastive model require the prepared So2Sat data and generated artifacts. Keep those in a shared artifact store for a production deployment; they are not included in Git.

## Local development

Install `requirements-dev.txt` for training, data preparation, evaluation, and MLOps commands. The smaller `requirements.txt` is for the Streamlit app runtime.
