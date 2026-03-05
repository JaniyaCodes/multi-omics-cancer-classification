# Multi-Omics Cancer Classification

This project trains a late-fusion neural network on:
- RNA expression
- DNA methylation
- Copy number variation (CNV)
- Clinical cancer labels

## Setup

```bash
uv sync
```

## Data

Large data files are not stored in Git.

Raw files:
https://drive.google.com/file/d/1Ji-To1nCvlynl8bL6EAtSraI0UFOvvSR/view?usp=sharing

Processed files:
https://drive.google.com/file/d/1dUIBw8SiUnPs9mT1GU0IDL5bgiKfgNZY/view?usp=drive_link

## Pipeline

Run from repo root.

1. Convert raw TSV -> Parquet:
```bash
uv run python preprocessing/tsv_to_parquet.py
```
This writes:
- `datasets/rna_expression_tcga_rsem_tpm.parquet`
- `datasets/dna_methylation_hm27.parquet`
- `datasets/cnv_gistic2_thresholded_by_gene.parquet`
- `datasets/clinical_labels_tcga.parquet`

2. Build model-ready processed data:
```bash
uv run python preprocessing/align_data.py
```
This writes:
- `datasets/processed/rna_2k.parquet`
- `datasets/processed/meth_2k.parquet`
- `datasets/processed/cnv_2k.parquet`
- `datasets/processed/labels.parquet`
- `datasets/processed/train_idx.npy`
- `datasets/processed/test_idx.npy`
- `datasets/processed/label_classes.npy`

3. Train model:
```bash
uv run python -m training.train
```
This writes:
- `experiments/model.pt`

4. Run inference with saved checkpoint:
```bash
uv run python -m training.predict
```