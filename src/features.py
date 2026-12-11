"""Feature preparation.

The V1..V28 columns are already anonymised PCA components, so there is nothing to
engineer there. Two things are worth doing:

* Amount is on a very different scale from the PCA features, and raw Time is a
  running index over two days. Raw Time is dropped: a model that learns "fraud
  happens at Time = 406" learns the position of that row in this particular file,
  which will not transfer to new data.
* Instead of raw Time we keep the hour of the day, which is a real repeating
  pattern (night-time transactions behave differently) and does generalise.

Scaling of Amount is left to the model that needs it (the logistic regression
pipeline), because tree models do not care about feature scale.
"""

import pandas as pd

PCA_FEATURES = [f"V{i}" for i in range(1, 29)]
FEATURE_COLUMNS = PCA_FEATURES + ["Amount", "hour_of_day"]
TARGET_COLUMN = "Class"


def add_features(df: pd.DataFrame) -> pd.DataFrame:
    """Add hour_of_day and drop the raw Time index column."""
    out = df.copy()
    # Time is seconds since the first transaction in the file, so one day is 86400 s.
    out["hour_of_day"] = (out["Time"] // 3600) % 24
    return out


def make_xy(train: pd.DataFrame, val: pd.DataFrame, test: pd.DataFrame):
    """Turn the three splits into feature matrices X and label vectors y."""
    train, val, test = add_features(train), add_features(val), add_features(test)
    X_train = train[FEATURE_COLUMNS]
    X_val = val[FEATURE_COLUMNS]
    X_test = test[FEATURE_COLUMNS]
    y_train = train[TARGET_COLUMN]
    y_val = val[TARGET_COLUMN]
    y_test = test[TARGET_COLUMN]
    return X_train, X_val, X_test, y_train, y_val, y_test
