"""
ASL Model Trainer
=================
Trains an SVM + Random Forest ensemble on the 63-feature landmark vectors
using Stratified 5-Fold Cross-Validation.

Outputs:
    - models/svm_model.pkl
    - models/rf_model.pkl
    - models/label_encoder.pkl
    - reports/kfold_report.md       (Markdown with accuracy + confusion matrix)
    - reports/confusion_matrix.png

Usage:
    python trainer.py
"""
import os
import sys
import json
import time
import warnings

import joblib
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")  # Non-interactive backend
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
)
from sklearn.model_selection import StratifiedKFold
from sklearn.preprocessing import LabelEncoder
from sklearn.svm import SVC

from config import (
    DATASET_PATH,
    FEATURE_VECTOR_SIZE,
    K_FOLDS,
    MODEL_DIR,
    RANDOM_STATE,
)

warnings.filterwarnings("ignore")

# ─── Report Output ──────────────────────────────────────
REPORT_DIR = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "reports")
os.makedirs(REPORT_DIR, exist_ok=True)
REPORT_PATH = os.path.join(REPORT_DIR, "kfold_report.md")
CONFUSION_MATRIX_PATH = os.path.join(REPORT_DIR, "confusion_matrix.png")
METRICS_JSON_PATH = os.path.join(REPORT_DIR, "metrics.json")


def load_dataset():
    """Load and validate the landmark CSV dataset."""
    if not os.path.exists(DATASET_PATH):
        print(f"[ERROR] Dataset not found at {DATASET_PATH}")
        print("        Run data_collector.py first to collect training data.")
        sys.exit(1)

    df = pd.read_csv(DATASET_PATH)
    print(f"[Trainer] Loaded {len(df)} samples, {df['label'].nunique()} classes")
    print(f"[Trainer] Class distribution:\n{df['label'].value_counts().to_string()}\n")

    X = df.iloc[:, 1:].values.astype(np.float32)
    y = df.iloc[:, 0].values

    assert X.shape[1] == FEATURE_VECTOR_SIZE, (
        f"Feature mismatch: expected {FEATURE_VECTOR_SIZE}, got {X.shape[1]}"
    )

    return X, y


def train_with_kfold(X, y, le):
    """
    Stratified K-Fold training for SVM and Random Forest.
    Returns the best models and per-fold metrics.
    """
    skf = StratifiedKFold(n_splits=K_FOLDS, shuffle=True, random_state=RANDOM_STATE)
    y_encoded = le.transform(y)

    fold_metrics = []
    best_svm = None
    best_rf = None
    best_ensemble_acc = 0.0

    all_y_true = []
    all_y_pred_ensemble = []

    print(f"[Trainer] Starting Stratified {K_FOLDS}-Fold Cross-Validation...")
    print("=" * 60)

    for fold_idx, (train_idx, val_idx) in enumerate(skf.split(X, y_encoded), 1):
        X_train, X_val = X[train_idx], X[val_idx]
        y_train, y_val = y_encoded[train_idx], y_encoded[val_idx]

        t_start = time.time()

        # ── SVM ──────────────────────────────────────────
        svm = SVC(
            kernel="rbf",
            C=10.0,
            gamma="scale",
            probability=True,
            random_state=RANDOM_STATE,
        )
        svm.fit(X_train, y_train)
        svm_pred = svm.predict(X_val)
        svm_acc = accuracy_score(y_val, svm_pred)

        # ─── Random Forest ────────────────────────────────
        rf = RandomForestClassifier(
            n_estimators=300,        # Increased for alphanumeric complexity
            max_depth=25,
            min_samples_split=5,
            random_state=RANDOM_STATE,
            n_jobs=-1,
        )
        rf.fit(X_train, y_train)
        rf_pred = rf.predict(X_val)
        rf_acc = accuracy_score(y_val, rf_pred)

        # ── Ensemble (soft voting via probabilities) ─────
        svm_proba = svm.predict_proba(X_val)
        rf_proba = rf.predict_proba(X_val)
        ensemble_proba = (svm_proba + rf_proba) / 2.0
        ensemble_pred = np.argmax(ensemble_proba, axis=1)
        ensemble_acc = accuracy_score(y_val, ensemble_pred)

        elapsed = time.time() - t_start

        fold_metrics.append({
            "fold": fold_idx,
            "svm_accuracy": round(svm_acc * 100, 2),
            "rf_accuracy": round(rf_acc * 100, 2),
            "ensemble_accuracy": round(ensemble_acc * 100, 2),
            "time_seconds": round(elapsed, 2),
        })

        print(f"  Fold {fold_idx}/{K_FOLDS}  |  SVM: {svm_acc:.4f}  |  "
              f"RF: {rf_acc:.4f}  |  Ensemble: {ensemble_acc:.4f}  |  "
              f"{elapsed:.1f}s")

        # Track best ensemble model
        if ensemble_acc > best_ensemble_acc:
            best_ensemble_acc = ensemble_acc
            best_svm = svm
            best_rf = rf

        all_y_true.extend(y_val.tolist())
        all_y_pred_ensemble.extend(ensemble_pred.tolist())

    print("=" * 60)
    avg_ensemble = np.mean([m["ensemble_accuracy"] for m in fold_metrics])
    print(f"[Trainer] Mean Ensemble Accuracy: {avg_ensemble:.2f}%\n")

    return best_svm, best_rf, fold_metrics, all_y_true, all_y_pred_ensemble


def save_models(svm, rf, le):
    """Export trained models as .pkl files."""
    joblib.dump(svm, os.path.join(MODEL_DIR, "svm_model.pkl"))
    joblib.dump(rf, os.path.join(MODEL_DIR, "rf_model.pkl"))
    joblib.dump(le, os.path.join(MODEL_DIR, "label_encoder.pkl"))
    print(f"[Trainer] Models saved to {MODEL_DIR}/")


def generate_confusion_matrix(y_true, y_pred, labels):
    """Generate and save a confusion matrix heatmap."""
    cm = confusion_matrix(y_true, y_pred)
    plt.figure(figsize=(14, 12))
    sns.heatmap(
        cm, annot=True, fmt="d", cmap="Blues",
        xticklabels=labels, yticklabels=labels,
        linewidths=0.5, linecolor="gray"
    )
    plt.title("ASL Ensemble Confusion Matrix (All Folds)", fontsize=14, fontweight="bold")
    plt.xlabel("Predicted", fontsize=12)
    plt.ylabel("Actual", fontsize=12)
    plt.tight_layout()
    plt.savefig(CONFUSION_MATRIX_PATH, dpi=150)
    plt.close()
    print(f"[Trainer] Confusion matrix saved to {CONFUSION_MATRIX_PATH}")


def generate_report(fold_metrics, y_true, y_pred, label_names):
    """Generate a Markdown report with K-Fold results."""
    avg_svm = np.mean([m["svm_accuracy"] for m in fold_metrics])
    avg_rf = np.mean([m["rf_accuracy"] for m in fold_metrics])
    avg_ens = np.mean([m["ensemble_accuracy"] for m in fold_metrics])
    total_time = sum(m["time_seconds"] for m in fold_metrics)

    report = f"""# ASL Translator — K-Fold Validation Report

## Configuration
| Parameter | Value |
|-----------|-------|
| K-Folds | {K_FOLDS} |
| SVM Kernel | RBF (C=10, gamma=scale) |
| RF Trees | 200 (max_depth=20) |
| Feature Vector | 63 (21 landmarks × 3 coords) |
| Normalization | Wrist-Centric (Point 0 subtraction + max-dist scaling) |

## Fold-Wise Results

| Fold | SVM Acc (%) | RF Acc (%) | Ensemble Acc (%) | Time (s) |
|------|------------|-----------|-----------------|----------|
"""
    for m in fold_metrics:
        report += (f"| {m['fold']} | {m['svm_accuracy']} | {m['rf_accuracy']} | "
                   f"{m['ensemble_accuracy']} | {m['time_seconds']} |\n")

    report += f"""
## Summary

| Metric | Value |
|--------|-------|
| **Mean SVM Accuracy** | {avg_svm:.2f}% |
| **Mean RF Accuracy** | {avg_rf:.2f}% |
| **Mean Ensemble Accuracy** | **{avg_ens:.2f}%** |
| **Total Training Time** | {total_time:.1f}s |

## Classification Report (All Folds Combined)

```
{classification_report(y_true, y_pred, target_names=label_names, zero_division=0)}
```

## Confusion Matrix

![Confusion Matrix](confusion_matrix.png)
"""

    with open(REPORT_PATH, "w") as f:
        f.write(report)
    print(f"[Trainer] Report saved to {REPORT_PATH}")

    # Also save metrics as JSON for Spring Boot dashboard
    metrics = {
        "folds": fold_metrics,
        "mean_svm_accuracy": round(avg_svm, 2),
        "mean_rf_accuracy": round(avg_rf, 2),
        "mean_ensemble_accuracy": round(avg_ens, 2),
        "total_training_time": round(total_time, 1),
        "num_classes": len(label_names),
        "feature_vector_size": FEATURE_VECTOR_SIZE,
    }
    with open(METRICS_JSON_PATH, "w") as f:
        json.dump(metrics, f, indent=2)
    print(f"[Trainer] Metrics JSON saved to {METRICS_JSON_PATH}")


def main():
    print("\n" + "=" * 60)
    print("  ASL Model Trainer — SVM + RF Ensemble")
    print("=" * 60 + "\n")

    # Load data
    X, y = load_dataset()

    # Encode labels
    le = LabelEncoder()
    le.fit(y)
    label_names = le.classes_.tolist()

    # Train with K-Fold
    best_svm, best_rf, fold_metrics, y_true, y_pred = train_with_kfold(X, y, le)

    # Save models
    save_models(best_svm, best_rf, le)

    # Generate confusion matrix
    generate_confusion_matrix(y_true, y_pred, label_names)

    # Generate report
    generate_report(fold_metrics, y_true, y_pred, label_names)

    print("\n[Trainer] ✓ Training pipeline complete.")


if __name__ == "__main__":
    main()
