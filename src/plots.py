"""Figures saved into results/."""

import matplotlib
matplotlib.use("Agg")  # write files without needing a display

import matplotlib.pyplot as plt
import numpy as np
from sklearn.calibration import calibration_curve
from sklearn.metrics import precision_recall_curve


def plot_results(results: dict, y_test, best_model_name: str, chosen_threshold: float,
                 out_path: str) -> None:
    """Two panels: precision-recall curves, and precision/recall vs threshold.

    results maps model name -> {"y_score": test scores, "pr_auc": float}.
    """
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 4.8))

    # Left: precision-recall curve for every model.
    for name, res in results.items():
        precision, recall, _ = precision_recall_curve(y_test, res["y_score"])
        ax1.plot(recall, precision, linewidth=1.6,
                 label=f"{name} (PR-AUC = {res['pr_auc']:.3f})")
    fraud_rate = float(np.mean(y_test))
    ax1.axhline(fraud_rate, color="grey", linestyle="--", linewidth=1,
                label=f"Random guess ({fraud_rate:.4f})")
    ax1.set_xlabel("Recall (share of fraud caught)")
    ax1.set_ylabel("Precision (share of alerts that are fraud)")
    ax1.set_title("Precision-recall curves (test set)")
    ax1.set_xlim(0, 1)
    ax1.set_ylim(0, 1.02)
    ax1.legend(loc="lower left", fontsize=8)
    ax1.grid(alpha=0.3)

    # Right: how precision and recall move as the threshold changes, for the
    # best model only, so the reader can see what the threshold choice costs.
    y_score = results[best_model_name]["y_score"]
    thresholds = np.linspace(0.01, 1.0, 200)
    precisions, recalls, f1s = [], [], []
    for t in thresholds:
        predicted = y_score >= t
        tp = np.sum(predicted & (y_test == 1))
        fp = np.sum(predicted & (y_test == 0))
        fn = np.sum((~predicted) & (y_test == 1))
        p = tp / (tp + fp) if (tp + fp) > 0 else 1.0
        r = tp / (tp + fn) if (tp + fn) > 0 else 0.0
        precisions.append(p)
        recalls.append(r)
        f1s.append(0.0 if p + r == 0 else 2 * p * r / (p + r))

    ax2.plot(thresholds, precisions, label="Precision")
    ax2.plot(thresholds, recalls, label="Recall")
    ax2.plot(thresholds, f1s, label="F1")
    ax2.axvline(chosen_threshold, color="black", linestyle=":", linewidth=1,
                label=f"Chosen threshold = {chosen_threshold:.2f}")
    ax2.set_xlabel("Decision threshold")
    ax2.set_ylabel("Score")
    ax2.set_title(f"{best_model_name}: metric vs threshold (test set)")
    ax2.set_ylim(0, 1.02)
    ax2.legend(fontsize=8)
    ax2.grid(alpha=0.3)

    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def plot_calibration(calibration: dict, y_test, out_path: str) -> None:
    """Reliability diagrams: predicted probability vs observed fraud rate.

    calibration maps model name -> {"raw": scores, "isotonic": scores}.
    One panel per model so the reader can see both a badly calibrated model and a
    well calibrated one. Points near the dashed line mean the probabilities can be
    read literally as fraud rates.
    """
    fig, axes = plt.subplots(1, len(calibration), figsize=(5.6 * len(calibration), 5.0))
    if len(calibration) == 1:
        axes = [axes]

    for ax, (name, scores) in zip(axes, calibration.items()):
        ax.plot([1e-5, 1], [1e-5, 1], "k--", linewidth=1, label="Perfect calibration")
        for label, key in [("Raw model", "raw"),
                           ("Isotonic (fit on validation)", "isotonic")]:
            fraction_positive, mean_predicted = calibration_curve(
                y_test, scores[key], n_bins=10, strategy="quantile"
            )
            # Bins with no fraud at all (or a predicted probability of exactly 0)
            # cannot be drawn on a log scale, so they are left out.
            keep = (fraction_positive > 0) & (mean_predicted > 0)
            ax.plot(mean_predicted[keep], fraction_positive[keep], marker="o",
                    linewidth=1.4, label=label)
        ax.set_xscale("log")
        ax.set_yscale("log")
        ax.set_xlabel("Mean predicted probability in bin (log scale)")
        ax.set_ylabel("Observed fraud rate in bin (log scale, empty bins hidden)")
        ax.set_title(f"{name}: calibration on the test set")
        ax.set_xlim(1e-5, 1.2)
        ax.legend(fontsize=8)
        ax.grid(alpha=0.3, which="both")

    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)
