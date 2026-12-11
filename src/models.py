"""The models we compare.

Three models, from simple to stronger:

* Logistic regression - the standard baseline for this dataset. It is fast and
  its probabilities are usually close to calibrated out of the box.
* Random forest - a bagged tree ensemble, very strong on tabular data.
* Histogram gradient boosting - boosted trees, usually the strongest of the
  three here and the fastest to train.

Because fraud is only ~0.17% of the rows, all three are told that the classes are
imbalanced (class_weight="balanced"), so they do not simply predict "not fraud"
for everything.
"""

import os
import re

import joblib
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

# Fitted models are cached here so that rerunning the experiment is quick.
CACHE_DIR = os.path.join("results", "cache")


def build_models(random_state: int = 42) -> dict:
    """Return {name: unfitted model}."""
    models = {
        "Logistic Regression": Pipeline([
            # Scaling matters for the linear model and is harmless otherwise.
            ("scaler", StandardScaler()),
            ("clf", LogisticRegression(
                class_weight="balanced", max_iter=1000, random_state=random_state
            )),
        ]),
        "Random Forest": RandomForestClassifier(
            n_estimators=100,
            # A depth cap keeps training time and model size reasonable without
            # hurting precision much on this dataset.
            max_depth=14,
            min_samples_leaf=2,
            class_weight="balanced_subsample",
            n_jobs=-1,
            random_state=random_state,
        ),
        "Gradient Boosting": HistGradientBoostingClassifier(
            max_iter=300,
            learning_rate=0.1,
            class_weight="balanced",
            random_state=random_state,
        ),
    }
    return models


def _cache_path(name: str) -> str:
    """File name for a cached model, e.g. 'Random Forest' -> 'random_forest.joblib'."""
    return os.path.join(CACHE_DIR, re.sub(r"[^a-z0-9]+", "_", name.lower()) + ".joblib")


def fit_models(models: dict, X_train, y_train, use_cache: bool = True) -> dict:
    """Fit every model, reusing a cached fit when one exists."""
    if use_cache:
        os.makedirs(CACHE_DIR, exist_ok=True)
    for name, model in models.items():
        path = _cache_path(name)
        if use_cache and os.path.exists(path):
            print(f"  loading cached {name}")
            models[name] = joblib.load(path)
            continue
        print(f"  fitting {name} ...")
        model.fit(X_train, y_train)
        if use_cache:
            joblib.dump(model, path)
    return models
