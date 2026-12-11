"""Run the whole experiment and write the results into results/.

Steps:
  1. load the data and split it into train / validation / test
  2. fit three models (cached in results/cache, so reruns are fast)
  3. pick a decision threshold on the validation set
  4. report the numbers on the test set (touched only once)
  5. check whether the probabilities are calibrated, and fix them if not
  6. save the results table, a JSON file with every number, and the figures

Usage:
    python run_experiment.py
"""

import json
import os
import time

import numpy as np
import pandas as pd
from sklearn.isotonic import IsotonicRegression

from src.data import load_data, split_data
from src.evaluation import (
    best_f1_threshold,
    expected_calibration_error,
    metrics_at_threshold,
    positive_scores,
    ranking_metrics,
    threshold_table,
)
from src.features import make_xy
from src.models import build_models, fit_models
from src.plots import plot_calibration, plot_results

RESULTS_DIR = "results"
RANDOM_STATE = 42


def main() -> None:
    os.makedirs(RESULTS_DIR, exist_ok=True)
    started = time.time()

    # ---------------------------------------------------------------- data
    df = load_data()
    fraud_rate = df["Class"].mean()
    print(f"Loaded {len(df):,} transactions, {int(df['Class'].sum())} fraud "
          f"({fraud_rate * 100:.3f}%)")

    train, val, test = split_data(df, random_state=RANDOM_STATE)
    X_train, X_val, X_test, y_train, y_val, y_test = make_xy(train, val, test)
    print(f"Split: train {len(X_train):,} | val {len(X_val):,} | test {len(X_test):,} "
          f"(fraud in test: {int(y_test.sum())})")

    # -------------------------------------------------------------- models
    models = build_models(random_state=RANDOM_STATE)
    models = fit_models(models, X_train, y_train)

    # ----------------------------------------------------------- evaluate
    per_model = {}
    for name, model in models.items():
        val_scores = positive_scores(model, X_val)
        test_scores = positive_scores(model, X_test)

        # Pick the threshold on validation data only, so the test set stays clean.
        threshold, val_f1 = best_f1_threshold(y_val, val_scores)

        entry = {
            "val_pr_auc": ranking_metrics(y_val, val_scores)["pr_auc"],
            "chosen_threshold": threshold,
            "val_f1_at_chosen_threshold": val_f1,
            "at_0.5": metrics_at_threshold(y_test, test_scores, 0.5),
            "at_chosen_threshold": metrics_at_threshold(y_test, test_scores, threshold),
            "ranking": ranking_metrics(y_test, test_scores),
            "ece": expected_calibration_error(y_test, test_scores),
            "test_scores": test_scores,
            "test_scores_raw": test_scores,
        }
        per_model[name] = entry

        m = entry["at_chosen_threshold"]
        print(f"\n{name}")
        print(f"  test PR-AUC {entry['ranking']['pr_auc']:.4f} | "
              f"ROC-AUC {entry['ranking']['roc_auc']:.4f} | "
              f"Brier {entry['ranking']['brier']:.5f}")
        print(f"  threshold {threshold:.2f} -> precision {m['precision']:.3f}, "
              f"recall {m['recall']:.3f}, F1 {m['f1']:.3f} "
              f"(TP {m['true_positives']}, FP {m['false_positives']}, "
              f"FN {m['false_negatives']})")

    # Best model by validation PR-AUC: the choice is made before looking at test.
    best_name = max(per_model, key=lambda n: per_model[n]["val_pr_auc"])
    best = per_model[best_name]
    print(f"\nBest model on validation PR-AUC: {best_name}")

    # -------------------------------------------------------- calibration
    # Class weighting and tree ensembles change the *scores* a model outputs, and
    # those scores are not always usable as probabilities. Isotonic regression
    # learns a monotonic map from score to probability on the validation set; we
    # then apply that map to the test scores. Ranking (PR-AUC) cannot change,
    # because the map is monotonic - only the probability scale changes.
    calibration = {}
    for name, model in models.items():
        raw_test = per_model[name]["test_scores_raw"]
        isotonic = IsotonicRegression(out_of_bounds="clip")
        isotonic.fit(positive_scores(model, X_val), y_val)
        calibrated_test = isotonic.predict(raw_test)
        calibration[name] = {
            "raw": {
                "brier": float(ranking_metrics(y_test, raw_test)["brier"]),
                "ece": expected_calibration_error(y_test, raw_test),
                "at_0.5": metrics_at_threshold(y_test, raw_test, 0.5),
            },
            "isotonic": {
                "brier": float(ranking_metrics(y_test, calibrated_test)["brier"]),
                "ece": expected_calibration_error(y_test, calibrated_test),
                "at_0.5": metrics_at_threshold(y_test, calibrated_test, 0.5),
            },
        }

    print("\nCalibration on test (Brier score and expected calibration error):")
    for name, c in calibration.items():
        print(f"  {name}")
        for kind in ("raw", "isotonic"):
            print(f"    {kind:9s} Brier {c[kind]['brier']:.5f} | "
                  f"ECE {c[kind]['ece']:.5f} | "
                  f"P@0.5 {c[kind]['at_0.5']['precision']:.3f} | "
                  f"R@0.5 {c[kind]['at_0.5']['recall']:.3f}")

    calib_rows = []
    for name, c in calibration.items():
        calib_rows.append({
            "model": name,
            "brier_raw": round(c["raw"]["brier"], 5),
            "brier_isotonic": round(c["isotonic"]["brier"], 5),
            "ece_raw": round(c["raw"]["ece"], 5),
            "ece_isotonic": round(c["isotonic"]["ece"], 5),
            "precision_at_0.5_raw": round(c["raw"]["at_0.5"]["precision"], 4),
            "precision_at_0.5_isotonic": round(c["isotonic"]["at_0.5"]["precision"], 4),
            "recall_at_0.5_raw": round(c["raw"]["at_0.5"]["recall"], 4),
            "recall_at_0.5_isotonic": round(c["isotonic"]["at_0.5"]["recall"], 4),
        })
    pd.DataFrame(calib_rows).to_csv(
        os.path.join(RESULTS_DIR, "calibration.csv"), index=False)

    # ------------------------------------------------------------- figures
    plot_results(
        {name: {"y_score": e["test_scores"], "pr_auc": e["ranking"]["pr_auc"]}
         for name, e in per_model.items()},
        y_test.values,
        best_name,
        best["chosen_threshold"],
        os.path.join(RESULTS_DIR, "results.png"),
    )
    # Show the model with the worst raw calibration next to the best model, so
    # the figure makes the point that calibration matters.
    by_ece = sorted(calibration, key=lambda n: calibration[n]["raw"]["ece"], reverse=True)
    shown = by_ece[:2] if best_name not in by_ece[:2] else by_ece[:1] + [best_name]
    cal_scores = {}
    for name in shown:
        raw = per_model[name]["test_scores_raw"]
        iso = IsotonicRegression(out_of_bounds="clip")
        iso.fit(positive_scores(models[name], X_val), y_val)
        cal_scores[name] = {"raw": raw, "isotonic": iso.predict(raw)}
    plot_calibration(cal_scores, y_test.values,
                     os.path.join(RESULTS_DIR, "calibration.png"))

    # ------------------------------------------------------------- outputs
    thresholds = threshold_table(y_test.values, per_model[best_name]["test_scores_raw"])
    thresholds.to_csv(os.path.join(RESULTS_DIR, "threshold_analysis.csv"), index=False)

    rows = []
    for name, e in per_model.items():
        rows.append({
            "model": name,
            "pr_auc": round(e["ranking"]["pr_auc"], 4),
            "roc_auc": round(e["ranking"]["roc_auc"], 4),
            "precision_at_0.5": round(e["at_0.5"]["precision"], 4),
            "recall_at_0.5": round(e["at_0.5"]["recall"], 4),
            "chosen_threshold": round(e["chosen_threshold"], 3),
            "precision_at_threshold": round(e["at_chosen_threshold"]["precision"], 4),
            "recall_at_threshold": round(e["at_chosen_threshold"]["recall"], 4),
            "f1_at_threshold": round(e["at_chosen_threshold"]["f1"], 4),
            "false_positives": e["at_chosen_threshold"]["false_positives"],
            "missed_fraud": e["at_chosen_threshold"]["false_negatives"],
            "brier": round(e["ranking"]["brier"], 5),
        })
    table = pd.DataFrame(rows)
    table.to_csv(os.path.join(RESULTS_DIR, "model_comparison.csv"), index=False)

    with open(os.path.join(RESULTS_DIR, "metrics.json"), "w") as f:
        json.dump({
            "dataset": {
                "name": "Credit Card Fraud Detection (ULB Machine Learning Group)",
                "source": "https://www.openml.org/d/1597",
                "rows": int(len(df)),
                "fraud_rows": int(df["Class"].sum()),
                "fraud_rate": float(fraud_rate),
            },
            "split": {"train": len(X_train), "validation": len(X_val),
                      "test": len(X_test), "fraud_in_test": int(y_test.sum()),
                      "random_state": RANDOM_STATE},
            "best_model": best_name,
            "models": {name: {k: v for k, v in e.items()
                              if not k.startswith("test_scores")}
                       for name, e in per_model.items()},
            "calibration": calibration,
            "runtime_seconds": round(time.time() - started, 1),
        }, f, indent=2)

    print("\n" + table.to_string(index=False))
    print(f"\nWrote results to {RESULTS_DIR}/ in {time.time() - started:.0f}s")


if __name__ == "__main__":
    main()
