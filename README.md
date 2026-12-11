# Credit card fraud detection

A card processor sees about 285,000 transactions in two days. Roughly 500 of them
are fraud, and each missed fraud costs money while each false alert costs an
analyst's time. This project builds a model that ranks transactions by how likely
they are to be fraud, then picks a decision threshold and checks whether the
predicted probabilities are usable as probabilities.

## The problem

The dataset is extremely imbalanced: 492 frauds out of 284,807 transactions
(0.173%). Accuracy is useless here. A model that predicts "not fraud" for every
row scores 99.83% accuracy and catches nothing, so the evaluation below is built
around precision, recall and PR-AUC instead.

## Dataset

Credit Card Fraud Detection, published by the Machine Learning Group of Universite
Libre de Bruxelles (ULB) and hosted on OpenML as dataset 1597:
<https://www.openml.org/d/1597>.

* 284,807 transactions made by European cardholders over two days.
* 30 numeric features: `Time` (seconds since the first transaction), `Amount`, and
  `V1`..`V28`, which are PCA components published in place of the original
  (confidential) features.
* 492 frauds, no missing values.

`scripts/download_data.py` downloads the file from OpenML and converts it to
`data/creditcard.csv.gz`, so no Kaggle account is needed.

## Approach

1. **Split first.** 60% train / 20% validation / 20% test, stratified on the label
   so each part keeps the same fraud rate. The validation set is used to pick the
   threshold and to calibrate probabilities. The test set is used once, for the
   numbers in this README.
2. **Features.** `V1`..`V28` are kept as they are. `Amount` is kept raw (the
   logistic regression pipeline scales it). Raw `Time` is dropped and replaced by
   `hour_of_day`, because raw `Time` is just a row index over these two days and a
   model that learns from it would not transfer to new data.
3. **Class imbalance.** Every model uses balanced class weights
   (`class_weight="balanced"`), so the loss treats a missed fraud as much more
   expensive than a false alert instead of ignoring the 0.17% class.
4. **Models.** Logistic regression (baseline), random forest, and histogram
   gradient boosting. All three are plain scikit-learn, no tuning beyond sensible
   defaults.
5. **Threshold.** Each model's threshold is chosen on the validation set as the one
   that maximises F1. The test set never influences it.
6. **Calibration.** Class weighting distorts the probability scale, so every model
   is also calibrated with isotonic regression fitted on the validation scores.

## Results

Test set: 56,962 transactions, 98 of them fraud.

| Model | PR-AUC | ROC-AUC | Precision | Recall | F1 | Threshold | False alerts | Missed fraud | Brier |
|---|---|---|---|---|---|---|---|---|---|
| Logistic Regression | 0.720 | 0.972 | 0.539 | 0.857 | 0.661 | 0.99 | 72 | 14 | 0.0230 |
| **Random Forest** | **0.842** | 0.951 | **0.837** | **0.837** | **0.837** | 0.35 | **16** | **16** | **0.00051** |
| Gradient Boosting | 0.738 | 0.961 | 0.777 | 0.816 | 0.796 | 0.92 | 23 | 18 | 0.00187 |

Precision, recall, F1 and the alert counts are measured at the threshold chosen on
the validation set (column "Threshold"). PR-AUC and ROC-AUC do not depend on a
threshold.

![Precision-recall curves and metrics vs threshold](results/results.png)

Reading the table:

* The random forest is the best model by PR-AUC (0.842) and by F1 (0.837). At its
  threshold it catches 82 of the 98 frauds in the test set while raising 16 false
  alerts, which is a workload an analyst can actually handle.
* The logistic regression has the highest ROC-AUC (0.972) and the worst PR-AUC
  (0.720). That gap is the reason PR-AUC is the number to trust here: ROC-AUC
  rewards ranking the large easy majority correctly, PR-AUC only rewards ranking
  fraud highly.
* The threshold matters more than the model. For the random forest, moving from
  0.35 to 0.85 drops false alerts from 16 to 2 but misses 35 frauds instead of 16.
  That trade-off is a business decision, not a modelling one. The full grid is in
  `results/threshold_analysis.csv`.

### Calibration

Balanced class weights deliberately shift the scores up, which breaks the meaning
of the output probability. Isotonic regression fitted on the validation set fixes
that without changing the ranking (a monotonic map cannot change PR-AUC).

| Model | Brier (raw) | Brier (isotonic) | ECE (raw) | ECE (isotonic) | Precision @ 0.5 (raw -> isotonic) | Recall @ 0.5 (raw -> isotonic) |
|---|---|---|---|---|---|---|
| Logistic Regression | 0.0230 | 0.00058 | 0.0654 | 0.00025 | 0.056 -> 0.830 | 0.898 -> 0.796 |
| Random Forest | 0.00051 | 0.00045 | 0.00140 | 0.00020 | 0.871 -> 0.845 | 0.755 -> 0.837 |
| Gradient Boosting | 0.00187 | 0.00057 | 0.0159 | 0.00031 | 0.465 -> 0.821 | 0.878 -> 0.796 |

The logistic regression is the clearest case: raw, a 0.5 threshold flags almost
everything (precision 0.056), because its scores sit near 1.0 for far more rows
than are actually fraud. After isotonic calibration, a 0.5 threshold means "more
likely fraud than not" and gives precision 0.830. ECE drops from 0.065 to 0.0003.

![Calibration before and after isotonic regression](results/calibration.png)

## What I would do next

* **Split by time, not at random.** A random split lets transactions from the same
  card land in both train and test, which flatters the scores. The next version
  would train on day 1 and test on day 2.
* **Put a price on each error.** With a real cost per false alert and per missed
  fraud, the threshold can be chosen to minimise expected cost instead of
  maximising F1.
* **Report uncertainty.** There are only 98 frauds in the test set, so PR-AUC has a
  wide confidence interval. Bootstrapping it would show how much of the gap
  between models is real.
* **Try better models and per-card features.** LightGBM with early stopping, plus
  features like transaction count and spend in the last hour per card, is where
  most of the remaining gain would come from.

## Repository layout

```
.
├── run_experiment.py        # runs everything, writes results/
├── scripts/
│   └── download_data.py     # downloads the dataset from OpenML
├── src/
│   ├── data.py              # loading and the train/validation/test split
│   ├── features.py          # feature preparation
│   ├── models.py            # the three models
│   ├── evaluation.py        # metrics, threshold search, calibration error
│   └── plots.py             # figures
├── notebooks/
│   └── 01_explore.ipynb     # data exploration and the results table
├── results/                 # metrics.json, tables, figures (generated)
└── requirements.txt
```

## How to run

```bash
pip install -r requirements.txt
python scripts/download_data.py    # ~144 MB download, writes data/creditcard.csv.gz
python run_experiment.py           # fits the models, writes results/
```

`run_experiment.py` caches fitted models in `results/cache/`, so a second run takes
seconds. Delete that folder to refit from scratch. The run takes about 90 seconds
on one CPU core.
