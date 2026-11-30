# Multi-Omics Cancer Classification

A machine learning research project exploring cancer classification
using multi-omics data, including RNA expression, DNA methylation,
and copy number variation (CNV).

This project uses a late-fusion neural network to combine biological
data modalities and evaluate their performance in cancer classification.

## Research Overview

Cancer classification using multiple molecular data sources can
provide insight into how different biological features contribute
to predictive performance.

The project explores:
- RNA gene expression
- DNA methylation
- Copy number variation (CNV)
- Late-fusion neural network architecture

## My Contributions

As a member of the project team, I contributed to:

- Data preprocessing, cleaning, normalization, and alignment
  across multiple omics datasets.
- Training and evaluating models using different combinations
  of omics modalities.
- Comparing model performance using accuracy and macro F1-score.
- Analyzing experimental results to evaluate the impact of
  individual data modalities.
- Contributing to model experimentation and research analysis.

## Experiments

| Experiment | Modalities |
|---|---|
| Full Model | RNA + Methylation + CNV |
| RNA Only | RNA |
| RNA + Methylation | RNA + Methylation |
| RNA + CNV | RNA + CNV |

## Results

| Model | Accuracy | Macro F1 |
|---|---:|---:|
| Full Model | 97.55% | 78.79% |
| RNA Only | 98.25% | 92.63% |
| RNA + Methylation | 97.90% | 80.77% |

The RNA-only experiment achieved the strongest performance
among the reported experiments in both accuracy and macro F1.

## Technologies

- Python
- Pandas
- NumPy
- PyTorch
- Machine Learning
- Neural Networks
- Multi-Omics Data Processing

## Original Repository

This project was developed collaboratively.

Original repository:
https://github.com/edwinkuruvila/multiomics_cancer_classification

My fork:
https://github.com/JaniyaCodes/multi-omics-cancer-classification

## Disclaimer

This project is for academic research and educational purposes.
It is not intended for clinical diagnosis or medical decision-making.
