from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch.utils.data import Dataset


class MultiOmicsDataset(Dataset):
    """
    Loads parquet files, loads split indices, return tensors per sample
    """

    def __init__(
        self, data_dir: str | Path = "datasets/processed", split: str = "train"
    ):
        data_dir = Path(data_dir)

        xr = pd.read_parquet(data_dir / "rna_2k.parquet").to_numpy(dtype=np.float32)
        xm = pd.read_parquet(data_dir / "meth_2k.parquet").to_numpy(dtype=np.float32)
        xc = pd.read_parquet(data_dir / "cnv_2k.parquet").to_numpy(dtype=np.float32)
        y = pd.read_parquet(data_dir / "labels.parquet")["label"].to_numpy(
            dtype=np.int64
        )
        # make Nans zero, meth data has nans
        xr = np.nan_to_num(xr, nan=0.0, posinf=0.0, neginf=0.0)
        xm = np.nan_to_num(xm, nan=0.0, posinf=0.0, neginf=0.0)
        xc = np.nan_to_num(xc, nan=0.0, posinf=0.0, neginf=0.0)

        # train_idx.py contains integer row positiions for training samples, same with test_idx.npy
        if split == "train":
            idx = np.load(data_dir / "train_idx.npy")
        else:
            idx = np.load(data_dir / "test_idx.npy")

        self.xr = torch.from_numpy(xr[idx])
        self.xm = torch.from_numpy(xm[idx])
        self.xc = torch.from_numpy(xc[idx])
        self.y = torch.from_numpy(y[idx])

    def __len__(self) -> int:
        return len(self.y)

    def __getitem__(self, i: int):
        return self.xr[i], self.xm[i], self.xc[i], self.y[i]
