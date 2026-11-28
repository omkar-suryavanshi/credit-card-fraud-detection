"""Load the credit-card fraud dataset and make a time-ordered split.

Dataset: 284,807 European card transactions over two days (Sept 2013), 492 frauds (0.17%).
V1..V28 are PCA components (anonymised by the bank); Amount is the transaction value in EUR.
Source: ULB Machine Learning Group, served by OpenML (id 1597).

The OpenML copy drops the original `Time` column but keeps the rows in chronological
order, so row order is used as the time axis for the split.
"""
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.datasets import fetch_openml

CACHE = Path(__file__).resolve().parents[1] / "data"
RAW_FEATURES = [f"V{i}" for i in range(1, 29)] + ["Amount"]
FEATURES = RAW_FEATURES + ["log_amount"]


def load_raw() -> pd.DataFrame:
    df = fetch_openml(data_id=1597, as_frame=True, parser="auto", data_home=str(CACHE)).frame
    df["Class"] = df["Class"].astype(str).str.strip("'").astype(int)
    for c in RAW_FEATURES:
        df[c] = pd.to_numeric(df[c])
    df["order"] = np.arange(len(df))       # chronological position
    return df


def add_features(df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()
    out["log_amount"] = np.log1p(out["Amount"])   # amounts are heavily skewed
    return out


def time_split(df: pd.DataFrame, train=0.6, val=0.2):
    """Train on the past, validate and test on the future (no shuffling = no leakage)."""
    df = df.sort_values("order").reset_index(drop=True)
    a, b = int(len(df) * train), int(len(df) * (train + val))
    return df.iloc[:a], df.iloc[a:b], df.iloc[b:]
