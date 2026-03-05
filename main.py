import pandas as pd
from pathlib import Path


def main():
    data = Path("datasets/processed")

    rna = pd.read_parquet(data / "rna_2k.parquet")
    meth = pd.read_parquet(data / "meth_2k.parquet")
    cnv = pd.read_parquet(data / "cnv_2k.parquet")
    labels = pd.read_parquet(data / "labels.parquet")

    print("Shapes:")
    print("rna:", rna.shape)
    print("meth:", meth.shape)
    print("cnv:", cnv.shape)
    print("labels:", labels.shape)

    # print("\nHead:")
    # print("\nrna")
    # print(rna.head())
    # print("\nmeth")
    # print(meth.head())
    # print("\ncnv")
    # print(cnv.head())
    # print("\nlabels")
    # print(labels.head())


if __name__ == "__main__":
    main()
