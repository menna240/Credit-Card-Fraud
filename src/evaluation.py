"""Evaluation helpers.

Accuracy is useless here: predicting "not fraud" for every transaction gives
99.83% accuracy while catching no fraud at all. So we look at:

* PR-AUC (average precision) - how well the model ranks fraud above normal
  transactions. This is the main summary number for a rare positive class.
* ROC-AUC - kept for comparison with other published work, but it is optimistic
  when the positive class is tiny.
* Precision, recall and F1 at a specific decision threshold, plus the confusion
  matrix behind them.
* Brier score and expected calibration error - are the predicted probabilities
  usable as probabilities?
"""

import numpy as np
import pandas as pd
from sklearn.metrics import (
    average_precision_score,
    brier_score_loss,
    confusion_matrix,
    precision_score,
    recall_score,
    roc_auc_score,
)


def positive_scores(model, X) -> np.ndarray:
    """Probability that each row is fraud."""
    return model.predict_proba(X)[:, 1]


def metrics_at_threshold(y_true, y_score, threshold: float = 0.5) -> dict:
    """Precision / recall / F1 and the confusion matrix at one threshold."""
    y_pred = (y_score >= threshold).astype(int)
    tn, fp, fn, tp = confusion_matrix(y_true, y_pred, labels=[0, 1]).ravel()
    precision = precision_score(y_true, y_pred, zero_division=0)
    recall = recall_score(y_true, y_pred, zero_division=0)
    f1 = 0.0 if (precision + recall) == 0 else 2 * precision * recall / (precision + recall)
    return {
        "threshold": float(threshold),
        "precision": float(precision),
        "recall": float(recall),
        "f1": float(f1),
        "true_positives": int(tp),
        "false_positives": int(fp),
        "false_negatives": int(fn),
        "true_negatives": int(tn),
    }


def best_f1_threshold(y_true, y_score, grid=None) -> tuple:
    """Threshold that maximises F1 on the given scores. Returns (threshold, f1).

    We search a fixed grid from 0.01 to 0.99 rather than every value that appears
    in the data. Some models push a lot of scores to exactly 1.0, and picking a
    threshold of 1.0 would then mean "flag only rows whose score is exactly 1.0",
    which is too fragile to be a sensible operating point.
    """
    if grid is None:
        grid = np.arange(0.01, 1.00, 0.01)
    best_threshold, best_f1 = 0.5, -1.0
    for threshold in grid:
        f1 = metrics_at_threshold(y_true, y_score, threshold)["f1"]
        if f1 > best_f1:
            best_threshold, best_f1 = float(threshold), float(f1)
    return best_threshold, best_f1


def ranking_metrics(y_true, y_score) -> dict:
    """Threshold-free metrics: PR-AUC, ROC-AUC, Brier score."""
    return {
        "pr_auc": float(average_precision_score(y_true, y_score)),
        "roc_auc": float(roc_auc_score(y_true, y_score)),
        "brier": float(brier_score_loss(y_true, y_score)),
    }


def threshold_table(y_true, y_score, thresholds=None) -> pd.DataFrame:
    """Precision / recall / F1 / alerts for a grid of thresholds.

    "Alerts" is the number of transactions the system would flag, which is the
    number a fraud team actually feels: each alert costs a manual review.
    """
    if thresholds is None:
        thresholds = np.arange(0.05, 0.96, 0.05)
    rows = []
    for t in thresholds:
        row = metrics_at_threshold(y_true, y_score, t)
        row["alerts"] = row["true_positives"] + row["false_positives"]
        rows.append(row)
    return pd.DataFrame(rows)


def expected_calibration_error(y_true, y_score, n_bins: int = 10) -> float:
    """Mean gap between predicted probability and observed fraud rate, by bin.

    A score of 0.0 means "when the model says 10%, it really is fraud about 10%
    of the time". Values are weighted by how many rows fall in each bin.
    """
    y_true = np.asarray(y_true)
    y_score = np.asarray(y_score)
    bin_edges = np.linspace(0.0, 1.0, n_bins + 1)
    # np.digitize gives the bin index of each score (1..n_bins).
    bin_ids = np.clip(np.digitize(y_score, bin_edges[1:-1]), 0, n_bins - 1)
    total = len(y_score)
    error = 0.0
    for b in range(n_bins):
        mask = bin_ids == b
        if not mask.any():
            continue
        gap = abs(y_score[mask].mean() - y_true[mask].mean())
        error += (mask.sum() / total) * gap
    return float(error)
