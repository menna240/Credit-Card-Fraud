"""Loading the data and splitting it into train / validation / test sets."""

import os

import pandas as pd
from sklearn.model_selection import train_test_split

DATA_PATH = os.path.join("data", "creditcard.csv.gz")


def load_data(path: str = DATA_PATH) -> pd.DataFrame:
    """Read the CSV into a DataFrame. Run scripts/download_data.py first."""
    if not os.path.exists(path):
        raise FileNotFoundError(
            f"{path} not found. Run `python scripts/download_data.py` first."
        )
    return pd.read_csv(path)


def split_data(df: pd.DataFrame, test_size: float = 0.2, val_size: float = 0.2,
               random_state: int = 42):
    """Split into train / validation / test (default 60% / 20% / 20%).

    The split is stratified on the label so every set keeps the same ~0.17%
    fraud rate. The validation set is used to pick a decision threshold and to
    calibrate probabilities; the test set is only touched once, for the final
    numbers reported in the README.
    """
    train_val, test = train_test_split(
        df, test_size=test_size, stratify=df["Class"], random_state=random_state
    )
    # val_size is a share of the whole data, so convert it to a share of train_val.
    val_fraction = val_size / (1.0 - test_size)
    train, val = train_test_split(
        train_val, test_size=val_fraction, stratify=train_val["Class"],
        random_state=random_state
    )
    return (train.reset_index(drop=True),
            val.reset_index(drop=True),
            test.reset_index(drop=True))
