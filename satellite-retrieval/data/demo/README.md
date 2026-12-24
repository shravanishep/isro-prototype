# Streamlit demo data

This folder contains a 500-record sample from the held-out So2Sat-LCZ42 v4 testing split, plus matching baseline and contrastive FAISS indexes. It lets the deployed app demonstrate real Sentinel-1/Sentinel-2 retrieval without downloading the full 3.5 GB test file.

So2Sat-LCZ42 is distributed under CC BY 4.0. The source dataset and citation are documented at [the dataset card](https://huggingface.co/datasets/zhu-xlab/So2Sat-LCZ42) and in the [project README](../../README.md). The bundled subset is not a full benchmark; the full local evaluation uses 24,188 test records.

Regenerate the bundle in a prepared local workspace with:

```powershell
python -m scripts.package_streamlit_demo
```
