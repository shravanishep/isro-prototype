# TerraMatch development guide

This note explains the choices in plain language and gives an interview-ready way to describe the system.

## What the sensors measure

Sentinel-2 is an optical sensor. Its bands measure reflected light at different wavelengths. B04, B03, and B02 correspond to red, green, and blue. The project also keeps all ten provided Sentinel-2 bands for the multispectral encoder.

Sentinel-1 is a synthetic aperture radar (SAR) sensor. It sends microwave energy and measures the returned signal, so it can observe at night and through many clouds. So2Sat stores complex channels and filtered intensity channels. TerraMatch uses the Lee-filtered VH and VV intensity channels for the SAR CNN and does not pretend complex real/imaginary values are color bands.

Both sensors are paired for the same sample. The matching index in both datasets preserves that alignment.

## CNNs, features, and embeddings

A convolutional neural network (CNN) learns local patterns such as edges and textures. ResNet18 is a familiar CNN with skip connections that help deeper layers learn. The baseline keeps the pretrained network’s feature layers and removes its ImageNet class-prediction layer. The result is a 512-number feature vector.

The trained model has three small CNN branches. One branch reads RGB, one reads the two SAR intensities, and one reads ten spectral bands. A small projection layer maps each branch to 128 values. L2 normalization makes every embedding a unit vector.

An embedding is a compact numeric description of an image. If two embeddings point in a similar direction, their dot product is large. For unit vectors, dot product equals cosine similarity. It is a ranking score and is not a calibrated probability.

## Contrastive learning

Training sees aligned optical, SAR, and multispectral views of a sample. Each pair of views from the same sample is a positive pair. InfoNCE encourages its two embeddings to have high similarity compared with other examples in the batch. The loss is applied in both directions for each modality pair. Images with the same LCZ class as the query are masked from the negative set, so the model does not push every same-class example away.

The held-out testing file is never used to select the model or calculate normalization statistics. The provided validation file is split into training and validation subsets for this experiment. This is a custom random split, and without city metadata it can contain geographic overlap.

## FAISS retrieval

FAISS stores normalized vectors in an IndexFlatIP index. IP means inner product. With normalized vectors, this is cosine similarity. The dashboard computes a query embedding, searches the index for the highest scores, and maps each position back to metadata. Metadata stores sample ID, label, modality, source and sample index, and model version.

There is one index per modality and model. In same-modal search, TerraMatch removes the exact sample ID from results. In cross-modal search, the aligned counterpart remains eligible. Metrics use class labels as relevance, so any gallery item with the same LCZ class is relevant.

## Metrics

Precision@K is the share of the top K results with the query’s class. Recall@K divides relevant retrieved results by every relevant item in the gallery. F1@K is the harmonic mean of precision and recall.

Average precision rewards relevant examples that appear early. TerraMatch AP@K sums precision at each relevant rank up to K and divides by the smaller of K and the number of relevant gallery examples. The reported mAP@K averages AP@K over query images. Search latency is measured separately from embedding latency.

## Data and normalization

HDF5 arrays are read lazily by sample. The code never loads both full archives into memory at once. Manifest records make the source file, array index, class, ID, and split explicit.

Sentinel-2 reflectance is clipped to a reasonable range and standardized per channel. SAR intensity is nonnegative, robustly clipped, log-compressed, and standardized. Means and standard deviations are computed on the training partition only, saved to data/processed/normalization_stats.json, and reused for validation, test, and trained-model inference.

## MLOps pieces

- **DVC** records dataset and model pipeline dependencies and outputs. A remote is needed to share large tracked files across machines.
- **MLflow** records actual training parameters, loss curves, checkpoints, and evaluation metrics in a local experiment store.
- **Docker** packages the Streamlit app and uses volumes for data and artifacts. Default inference is CPU-friendly.
- **GitHub Actions** installs a small test stack, lints, and runs fixtures. It does not download the dataset or train a model.
- **Retrieval logging** stores modality, model, latency, and success/failure only. It does not store uploaded image content.

## End-to-end story for an interview

1. A paired So2Sat HDF5 record supplies the SAR and optical views and a 17-class LCZ label.
2. Training-only channel statistics are calculated and reused consistently.
3. The baseline extracts ImageNet ResNet18 features. The trained model learns a shared embedding space with paired InfoNCE and same-class negative masking.
4. Gallery embeddings are normalized and added to separate FAISS inner-product indexes.
5. A user chooses a query modality, target modality, model, and top 5 or 10. TerraMatch embeds the query, searches, excludes itself for same-modal search, and displays the ranked results and similarities.
6. A standalone script compares both models on the same held-out test records using class-label relevance and exports CSV/JSON reports.
7. DVC describes the repeatable stages, MLflow tracks actual runs, and CI checks the code on tiny fixtures.

## Things to explain honestly

The supplied files do not include the large original training set. The split is therefore an experiment based on the provided validation set, not the official benchmark protocol. Geographic independence is not claimed. The data are only 32×32 pixels and carry broad LCZ labels, so semantically similar classes do not necessarily mean visually identical tiles. Cross-modal counterpart inclusion is documented and same-class metrics can include many relevant results. A trained model is not assumed to beat the baseline; use generated evaluation output to make that claim.

For the full GPU experiment, use the same training command and parameters in Kaggle or Colab after transferring the two local archives. Return the checkpoint, normalization_stats.json, training_history.json, and evaluation reports to the project artifacts.
