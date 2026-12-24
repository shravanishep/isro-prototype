# TerraMatch application

This folder contains the Python package, Streamlit dashboard, DVC pipeline, and tests. Start at the [repository README](../README.md) for dataset setup, commands, evaluation methodology, and the project overview.

## Streamlit Community Cloud

Deploy the `main` or `terramatch-v2` branch with `satellite-retrieval/app.py` as the main file. The adjacent `requirements.txt` contains the app dependencies. A fresh deployment uses a bundled 500-record sample from the real So2Sat-LCZ42 v4 test split with precomputed indexes, so retrieval works without downloading the full multi-gigabyte archives.

The cloud sample is not a full benchmark. The full 24,188-record test gallery, training archives, and complete workflow remain in the local MLOps workspace. See `data/demo/README.md` for attribution and regeneration instructions.

## Local development

Install `requirements-dev.txt` for training, data preparation, evaluation, and MLOps commands. The smaller `requirements.txt` is for the Streamlit app runtime.
