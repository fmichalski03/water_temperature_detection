#!/usr/bin/env python3
"""Regresja logistyczna na jednej cesze: RMS [dBFS] (ocena 5-krotną walidacją krzyżową)."""
import csv
import json
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.dummy import DummyClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, balanced_accuracy_score, f1_score, roc_auc_score, roc_curve
from sklearn.model_selection import StratifiedKFold, cross_val_predict
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

METADATA = Path("reports/stage1/metadata.csv")
OUTPUT = Path("reports/rms_baseline")
SEED = 42


def load_data():
    with METADATA.open(encoding="utf-8") as f:
        rows = [r for r in csv.DictReader(f)
                if r["status"] == "ok" and r["class"] in ("cold", "hot")
                and np.isfinite(float(r["rms_dbfs"]))]
    X = np.array([[float(r["rms_dbfs"])] for r in rows])
    y = np.array([int(r["class"] == "hot") for r in rows])
    return rows, X, y


def metrics(y, prob):
    pred = prob >= .5
    return dict(accuracy=accuracy_score(y, pred),
                balanced_accuracy=balanced_accuracy_score(y, pred),
                macro_f1=f1_score(y, pred, average="macro"),
                roc_auc=roc_auc_score(y, prob))


def plot(X, y, prob, auc, path):
    fig, (roc_ax, scatter_ax) = plt.subplots(1, 2, figsize=(11, 4))
    fpr, tpr, _ = roc_curve(y, prob)
    roc_ax.plot(fpr, tpr, label=f"AUC = {auc:.3f}")
    roc_ax.plot([0, 1], [0, 1], "--", color="gray")
    roc_ax.set(xlabel="False positive rate", ylabel="True positive rate", title="ROC (predykcje out-of-fold)")
    roc_ax.legend()
    for name, value, color in [("cold", 0, "steelblue"), ("hot", 1, "tomato")]:
        scatter_ax.scatter(X[y == value, 0], prob[y == value], label=name, s=15, alpha=.5, color=color)
    scatter_ax.axhline(.5, linestyle="--", color="gray")
    scatter_ax.set(xlabel="RMS [dBFS]", ylabel="P(hot), out-of-fold", title="Predykcja wyłącznie z RMS")
    scatter_ax.legend()
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def main():
    rows, X, y = load_data()
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=SEED)
    model = make_pipeline(StandardScaler(), LogisticRegression(max_iter=1000))

    # Każda predykcja pochodzi z foldu, w którym próbka nie była w treningu.
    prob = cross_val_predict(model, X, y, cv=cv, method="predict_proba")[:, 1]
    dummy = cross_val_predict(DummyClassifier(strategy="prior"), X, y, cv=cv, method="predict_proba")[:, 1]
    result = dict(n=len(rows), seed=SEED, metrics=metrics(y, prob), dummy_metrics=metrics(y, dummy))

    OUTPUT.mkdir(parents=True, exist_ok=True)
    (OUTPUT / "metrics.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
    with (OUTPUT / "predictions.csv").open("w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["path", "class", "rms_dbfs", "oof_probability_hot"])
        for r, x, p in zip(rows, X[:, 0], prob):
            writer.writerow([r["path"], r["class"], x, p])
    plot(X, y, prob, result["metrics"]["roc_auc"], OUTPUT / "rms_classifier.png")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
