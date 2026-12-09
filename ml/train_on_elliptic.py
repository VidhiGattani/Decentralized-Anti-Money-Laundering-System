"""
Train Isolation Forest on the Elliptic Bitcoin AML Dataset.

The Elliptic dataset contains 203,769 Bitcoin transactions with 166 features.
46,564 are labeled: 4,545 illicit (class 1) and 42,019 licit (class 2).

We train on LICIT transactions so the model learns what "normal" blockchain
activity looks like. At inference, transactions deviating from this learned
normal are scored as anomalous.

Usage:
    python -m ml.train_on_elliptic

Produces:
    - ml/models/isolation_forest_elliptic.joblib
    - ml/models/elliptic_scaler.joblib
    - Evaluation metrics printed to console
"""

import os
import sys
import numpy as np
import pandas as pd
import joblib
import time
from sklearn.ensemble import IsolationForest
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import (
    roc_auc_score, f1_score, precision_score, recall_score,
    classification_report
)

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from ml.config import (
    DATA_DIR, MODELS_DIR, RANDOM_SEED,
    IF_N_ESTIMATORS, IF_CONTAMINATION, IF_RANDOM_STATE
)


def load_elliptic():
    """Load and prepare the Elliptic dataset (memory-efficient)."""
    elliptic_dir = os.path.join(DATA_DIR, "elliptic")
    features_path = os.path.join(elliptic_dir, "elliptic_txs_features.csv")
    classes_path = os.path.join(elliptic_dir, "elliptic_txs_classes.csv")

    if not os.path.exists(features_path):
        raise FileNotFoundError(
            f"Elliptic dataset not found at {elliptic_dir}\n"
            "Download from: https://www.kaggle.com/datasets/ellipticco/elliptic-data-set"
        )

    # Step 1: Load labels first (small file)
    print("Loading Elliptic labels...")
    classes_df = pd.read_csv(classes_path)
    classes_df.columns = ["txId", "class"]

    # Build lookup: txId -> label (only labeled ones)
    label_map = {}
    for _, row in classes_df.iterrows():
        c = str(row["class"]).strip()
        if c == "1":
            label_map[int(row["txId"])] = 1   # illicit
        elif c == "2":
            label_map[int(row["txId"])] = 0   # licit

    labeled_ids = set(label_map.keys())
    print(f"  Found {len(labeled_ids):,} labeled transactions")

    # Step 2: Load features in chunks, keeping only labeled rows
    print("Loading Elliptic features (chunked for memory efficiency)...")
    chunks = []
    chunk_size = 20000
    for chunk in pd.read_csv(features_path, header=None, chunksize=chunk_size):
        # Column 0 is txId
        mask = chunk.iloc[:, 0].isin(labeled_ids)
        if mask.any():
            chunks.append(chunk[mask])

    features_df = pd.concat(chunks, ignore_index=True)
    del chunks  # Free memory

    tx_ids = features_df.iloc[:, 0].astype(int).values
    X_labeled = features_df.iloc[:, 1:].values.astype(np.float32)
    feature_names = [f"f{i}" for i in range(X_labeled.shape[1])]

    y_labeled = np.array([label_map[tx_id] for tx_id in tx_ids])

    print(f"\nElliptic Dataset Summary:")
    print(f"  Labeled transactions: {len(y_labeled):,}")
    print(f"  Illicit (class 1): {(y_labeled == 1).sum():,} ({(y_labeled == 1).mean()*100:.1f}%)")
    print(f"  Licit (class 0): {(y_labeled == 0).sum():,} ({(y_labeled == 0).mean()*100:.1f}%)")
    print(f"  Features: {X_labeled.shape[1]}")

    return X_labeled, y_labeled, feature_names


def train_and_evaluate():
    """Train Isolation Forest on Elliptic and evaluate."""
    start_time = time.time()
    print("=" * 60)
    print("TRAINING ISOLATION FOREST ON ELLIPTIC DATASET")
    print("=" * 60)

    X, y, feature_names = load_elliptic()

    # Split: train on licit only, evaluate on all labeled
    licit_mask = y == 0
    X_licit = X[licit_mask]

    print(f"\nTraining set (licit only): {len(X_licit):,} transactions")

    # Scale features
    print("Scaling features...")
    scaler = StandardScaler()
    X_licit_scaled = scaler.fit_transform(X_licit)
    X_all_scaled = scaler.transform(X)

    # Handle NaN/inf after scaling
    X_licit_scaled = np.nan_to_num(X_licit_scaled, nan=0.0, posinf=10, neginf=-10)
    X_all_scaled = np.nan_to_num(X_all_scaled, nan=0.0, posinf=10, neginf=-10)

    # Train Isolation Forest
    print(f"\nTraining Isolation Forest (n_estimators={IF_N_ESTIMATORS})...")
    model = IsolationForest(
        n_estimators=IF_N_ESTIMATORS,
        contamination=IF_CONTAMINATION,
        max_samples='auto',
        random_state=IF_RANDOM_STATE,
        n_jobs=-1,
        verbose=0,
    )
    model.fit(X_licit_scaled)
    print("  Training complete.")

    # Score all labeled transactions
    print("\nScoring all labeled transactions...")
    raw_scores = -model.decision_function(X_all_scaled)
    # Normalize to [0, 1]
    s_min, s_max = raw_scores.min(), raw_scores.max()
    if s_max - s_min > 0:
        scores = (raw_scores - s_min) / (s_max - s_min)
    else:
        scores = np.zeros_like(raw_scores)

    # Find optimal threshold
    best_f1, best_thresh = 0, 0.5
    for t in np.arange(0.1, 0.95, 0.01):
        preds = (scores >= t).astype(int)
        f = f1_score(y, preds, zero_division=0)
        if f > best_f1:
            best_f1, best_thresh = f, t

    predictions = (scores >= best_thresh).astype(int)

    # Evaluation
    print(f"\n{'='*60}")
    print("ELLIPTIC EVALUATION RESULTS")
    print(f"{'='*60}")
    print(f"Optimal threshold: {best_thresh:.2f}")
    print(f"\nAUC-ROC: {roc_auc_score(y, scores):.4f}")
    print(f"F1-Score: {f1_score(y, predictions):.4f}")
    print(f"Precision: {precision_score(y, predictions):.4f}")
    print(f"Recall: {recall_score(y, predictions):.4f}")
    print(f"\nClassification Report:")
    print(classification_report(y, predictions, target_names=["Licit", "Illicit"]))

    # Save model and scaler
    model_path = os.path.join(MODELS_DIR, "isolation_forest_elliptic.joblib")
    scaler_path = os.path.join(MODELS_DIR, "elliptic_scaler.joblib")
    meta_path = os.path.join(MODELS_DIR, "elliptic_model_meta.joblib")

    joblib.dump(model, model_path)
    joblib.dump(scaler, scaler_path)
    joblib.dump({
        "feature_count": X.shape[1],
        "feature_names": feature_names,
        "optimal_threshold": best_thresh,
        "auc_roc": float(roc_auc_score(y, scores)),
        "f1_score": float(best_f1),
        "train_size": int(len(X_licit)),
        "total_labeled": int(len(y)),
    }, meta_path)

    print(f"\nModel saved to: {model_path}")
    print(f"Scaler saved to: {scaler_path}")
    print(f"Metadata saved to: {meta_path}")

    elapsed = time.time() - start_time
    print(f"\nTraining complete in {elapsed:.1f}s")

    return model, scaler


if __name__ == "__main__":
    train_and_evaluate()
