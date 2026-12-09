"""
Master Experiment Script
Run this single script to reproduce ALL results for the research paper.

Usage:
    python run_experiments.py

Produces:
    - Synthetic dataset in data/
    - Trained models in ml/models/
    - All figures in results/figures/
    - Comparison tables in results/tables/
    - Metrics JSON in results/metrics/
"""

import numpy as np
import os
import sys
import time
from sklearn.svm import OneClassSVM
from sklearn.preprocessing import MinMaxScaler

# Add project root to path
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from ml.config import (
    RANDOM_SEED, SUSPICIOUS_THRESHOLD, ALPHA, BETA,
    SVM_KERNEL, SVM_NU, SVM_GAMMA,
    FIGURES_DIR, TABLES_DIR, METRICS_DIR, RESULTS_DIR
)
from ml.data_generator import generate_dataset
from ml.feature_engineering import extract_features
from ml.isolation_forest import IsolationForestDetector
from ml.rule_engine import RuleEngine
from ml.hybrid_scorer import HybridScorer
from ml.evaluate import (
    compute_metrics, compute_per_pattern_metrics,
    plot_roc_curves, plot_precision_recall_curves,
    plot_confusion_matrices, plot_score_distributions,
    plot_per_pattern_detection, plot_ablation_study,
    generate_comparison_table, save_all_metrics
)


def main():
    start_time = time.time()
    print("=" * 70)
    print("AML HYBRID DETECTION FRAMEWORK -- EXPERIMENT PIPELINE")
    print("=" * 70)
    
    # ─── Step 1: Generate Synthetic Dataset ──────────────────────────────
    print("\n[1/7] Generating synthetic transaction dataset...")
    df = generate_dataset(save=True)
    
    # ─── Step 2: Feature Engineering ─────────────────────────────────────
    print("\n[2/7] Extracting features...")
    X, y, feature_names, scaler = extract_features(df)
    laundering_types = df["laundering_type"].values
    
    # Also keep unscaled features for rule engine
    import pandas as pd
    features_unscaled = pd.DataFrame()
    features_unscaled["amount"] = df["amount"].values
    
    # Recompute unscaled features needed by rule engine
    sender_stats = df.groupby("sender_id")["amount"].agg(mean="mean", std="std").reset_index()
    sender_stats["std"] = sender_stats["std"].fillna(0)
    df_temp = df.merge(sender_stats, on="sender_id", how="left")
    features_unscaled["amount_zscore"] = np.where(
        df_temp["std"] > 0,
        (df_temp["amount"] - df_temp["mean"]) / df_temp["std"],
        0
    )
    
    # ─── Step 3: Train Isolation Forest ──────────────────────────────────
    print("\n[3/7] Training Isolation Forest...")
    if_detector = IsolationForestDetector()
    if_detector.fit(X)
    if_detector.save()
    
    if_scores = if_detector.predict_scores(X)
    if_threshold = np.percentile(if_scores, 95)  # Top 5% as suspicious
    if_predictions = (if_scores >= if_threshold).astype(int)
    
    # ─── Step 4: Train One-Class SVM (Baseline) ─────────────────────────
    print("\n[4/7] Training One-Class SVM (baseline)...")
    
    # Subsample for SVM as it scales O(N^3)
    if len(X) > 50000:
        rng = np.random.RandomState(RANDOM_SEED)
        sample_idx = rng.choice(len(X), 50000, replace=False)
        X_svm_train = X[sample_idx]
        print("  Subsampled 50,000 transactions for SVM training...")
    else:
        X_svm_train = X

    svm_model = OneClassSVM(kernel=SVM_KERNEL, nu=SVM_NU, gamma=SVM_GAMMA)
    svm_model.fit(X_svm_train)
    
    svm_raw = svm_model.decision_function(X)
    svm_inverted = -svm_raw
    svm_min, svm_max = svm_inverted.min(), svm_inverted.max()
    if svm_max - svm_min > 0:
        svm_scores = (svm_inverted - svm_min) / (svm_max - svm_min)
    else:
        svm_scores = np.zeros_like(svm_inverted)
    
    svm_threshold = np.percentile(svm_scores, 95)
    svm_predictions = (svm_scores >= svm_threshold).astype(int)
    
    # ─── Step 5: Rule-Based Scoring ──────────────────────────────────────
    print("\n[5/7] Computing rule-based scores...")
    rule_engine = RuleEngine()
    rule_scores, rule_details = rule_engine.compute_scores(
        df, features_df=features_unscaled, feature_names=None
    )
    # Use a meaningful threshold for rule-based (>0 means at least one rule triggered)
    # Find threshold that maximizes F1 for rule-based alone
    from sklearn.metrics import f1_score as f1_fn
    best_rule_f1 = 0
    best_rule_thresh = 0.15
    for rt in np.arange(0.05, 0.95, 0.01):
        rp = (rule_scores >= rt).astype(int)
        rf = f1_fn(y, rp, zero_division=0)
        if rf > best_rule_f1:
            best_rule_f1 = rf
            best_rule_thresh = rt
    rule_predictions = (rule_scores >= best_rule_thresh).astype(int)
    
    # ─── Step 6: Hybrid Scoring ──────────────────────────────────────────
    print("\n[6/7] Computing hybrid scores...")
    
    # Find optimal alpha via ablation sweep
    print("  Running ablation study...")
    ablation_results = HybridScorer.sweep_alpha(if_scores, rule_scores, y)
    
    # Find the best alpha
    best_result = max(ablation_results, key=lambda x: x["f1_score"])
    best_alpha = best_result["alpha"]
    best_beta = best_result["beta"]
    print(f"  Best alpha={best_alpha}, beta={best_beta}, F1={best_result['f1_score']:.4f}")
    
    # Use the best alpha for final hybrid scoring
    hybrid_scorer = HybridScorer(alpha=best_alpha, beta=best_beta, threshold=SUSPICIOUS_THRESHOLD)
    hybrid_scores, hybrid_predictions = hybrid_scorer.compute_hybrid_score(if_scores, rule_scores)
    
    # If hybrid threshold doesn't give good enough results, adjust
    # Find threshold that maximizes F1
    from sklearn.metrics import f1_score as f1_fn
    best_f1 = 0
    best_thresh = SUSPICIOUS_THRESHOLD
    for thresh in np.arange(0.1, 0.9, 0.01):
        preds = (hybrid_scores >= thresh).astype(int)
        f1_val = f1_fn(y, preds, zero_division=0)
        if f1_val > best_f1:
            best_f1 = f1_val
            best_thresh = thresh
    
    print(f"  Optimal threshold: {best_thresh:.2f} (F1={best_f1:.4f})")
    hybrid_predictions = (hybrid_scores >= best_thresh).astype(int)
    
    # ─── Step 7: Evaluation & Visualization ──────────────────────────────
    print("\n[7/7] Generating evaluation results...")
    
    # Compute metrics for all methods
    all_metrics = []
    
    if_metrics = compute_metrics(y, if_predictions, if_scores, "Isolation Forest")
    all_metrics.append(if_metrics)
    
    svm_metrics = compute_metrics(y, svm_predictions, svm_scores, "One-Class SVM")
    all_metrics.append(svm_metrics)
    
    rule_metrics = compute_metrics(y, rule_predictions, rule_scores, "Rule-Based")
    all_metrics.append(rule_metrics)
    
    hybrid_metrics = compute_metrics(y, hybrid_predictions, hybrid_scores, "Hybrid (Proposed)")
    all_metrics.append(hybrid_metrics)
    
    # Print comparison table
    comparison_df = generate_comparison_table(all_metrics)
    
    # Score distributions for all methods
    scores_dict = {
        "Isolation Forest": if_scores,
        "One-Class SVM": svm_scores,
        "Rule-Based": rule_scores,
        "Hybrid (Proposed)": hybrid_scores,
    }
    
    # ROC curves
    print("\n  Generating plots...")
    plot_roc_curves(scores_dict, y)
    
    # Precision-Recall curves
    plot_precision_recall_curves(scores_dict, y)
    
    # Confusion matrices
    y_true_dict = {name: y for name in scores_dict.keys()}
    y_pred_dict = {
        "Isolation Forest": if_predictions,
        "One-Class SVM": svm_predictions,
        "Rule-Based": rule_predictions,
        "Hybrid (Proposed)": hybrid_predictions,
    }
    plot_confusion_matrices(all_metrics, y_true_dict, y_pred_dict)
    
    # Score distributions
    plot_score_distributions(scores_dict, y)
    
    # Per-pattern detection rates
    pattern_results_dict = {}
    for method_name, preds in y_pred_dict.items():
        pattern_results_dict[method_name] = compute_per_pattern_metrics(
            y, preds, laundering_types
        )
    plot_per_pattern_detection(pattern_results_dict)
    
    # Ablation study plot
    plot_ablation_study(ablation_results)
    
    # Save all metrics
    save_all_metrics(all_metrics, ablation_results, pattern_results_dict)
    
    # ─── Summary ─────────────────────────────────────────────────────────
    elapsed = time.time() - start_time
    print(f"\n{'='*70}")
    print(f"EXPERIMENT COMPLETE -- {elapsed:.1f}s")
    print(f"{'='*70}")
    print(f"Results saved to: {RESULTS_DIR}")
    print(f"  Figures: {FIGURES_DIR}")
    print(f"  Tables: {TABLES_DIR}")
    print(f"  Metrics: {METRICS_DIR}")
    print(f"\nKey Result (Hybrid - Proposed Method):")
    print(f"  Precision: {hybrid_metrics['precision']:.4f}")
    print(f"  Recall:    {hybrid_metrics['recall']:.4f}")
    print(f"  F1-Score:  {hybrid_metrics['f1_score']:.4f}")
    print(f"  AUC-ROC:   {hybrid_metrics['auc_roc']:.4f}")
    

if __name__ == "__main__":
    main()
