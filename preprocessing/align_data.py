from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder


def topk_by_variance(df: pd.DataFrame, k: int) -> pd.DataFrame:
    """
    keep genes that have highest variance across the data sets, drop genes that are constant
    """
    k = min(k, df.shape[0])
    keep = df.var(axis=1).sort_values(ascending=False).head(k).index
    return df.loc[keep]


def set_index_fallback(df: pd.DataFrame, preferred: str = "Sample") -> pd.DataFrame:
    if preferred in df.columns:
        return df.set_index(preferred)
    return df.set_index(df.columns[0])


def main() -> None:
    data = Path("datasets")
    out = Path("datasets/processed")
    top_k = 2000
    test_size = 0.2
    random_state = 42
    out.mkdir(parents=True, exist_ok=True)

    rna = set_index_fallback(
        pd.read_parquet(data / "rna_expression_tcga_rsem_tpm.parquet")
    )
    meth = set_index_fallback(pd.read_parquet(data / "dna_methylation_hm27.parquet"))
    cnv = set_index_fallback(
        pd.read_parquet(data / "cnv_gistic2_thresholded_by_gene.parquet")
    )
    pheno = pd.read_parquet(data / "clinical_labels_tcga.parquet")

    # keep only samples present in all columns
    common = sorted(set(rna.columns) & set(meth.columns) & set(cnv.columns))
    rna = rna[common]
    meth = meth[common]
    cnv = cnv[common]

    # keep only sample and label column from pheno
    pheno_cols = list(pheno.columns)
    sample_col = "sample"
    label_col = "_primary_disease"

    # drop samples with missing labels, filter omics matrix to only include labeled sample list
    labels = pheno.set_index(sample_col)[label_col].reindex(common).dropna()
    common = labels.index.tolist()
    rna = rna[common]
    meth = meth[common]
    cnv = cnv[common]

    rna2k = topk_by_variance(rna, top_k)
    meth2k = topk_by_variance(meth, top_k)
    cnv2k = topk_by_variance(cnv, top_k)

    # transpose
    xr = rna2k.T.astype("float32")
    xm = meth2k.T.astype("float32")
    xc = cnv2k.T.astype("float32")

    encoder = LabelEncoder()
    y = pd.Series(encoder.fit_transform(labels), index=labels.index, name="label")

    idx = np.arange(len(y))
    train_idx, test_idx = train_test_split(
        idx,
        test_size=test_size,
        stratify=y.values,
        random_state=random_state,
    )

    xr.to_parquet(out / "rna_2k.parquet")
    xm.to_parquet(out / "meth_2k.parquet")
    xc.to_parquet(out / "cnv_2k.parquet")
    y.to_frame().to_parquet(out / "labels.parquet")
    np.save(out / "train_idx.npy", train_idx)
    np.save(out / "test_idx.npy", test_idx)
    np.save(out / "label_classes.npy", encoder.classes_)


if __name__ == "__main__":
    main()
