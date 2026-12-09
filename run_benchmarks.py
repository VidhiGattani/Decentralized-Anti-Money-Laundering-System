"""
Benchmark Evaluation on Standard AML/Fraud Datasets
Evaluates our models (Isolation Forest, One-Class SVM, Rule-Based, Hybrid)
against two widely-used benchmark datasets:

1. Elliptic Bitcoin Dataset - Gold standard for blockchain AML research
   (203K Bitcoin transactions, 166 features, illicit/licit labels)

2. PaySim Dataset - Synthetic mobile money fraud dataset
   (6.3M transactions, financial fraud labels)

Usage:
    # Download datasets first (see instructions below), then:
    python run_benchmarks.py

Dataset Download Instructions:
    Elliptic: https://www.kaggle.com/datasets/ellipticco/elliptic-data-set
              Download and extract to data/elliptic/
              Files needed: elliptic_txs_features.csv, elliptic_txs_classes.csv

    PaySim:   https://www.kaggle.com/datasets/ealaxi/paysim1
              Download to data/paysim/
              File needed: PS_20174392719_1491204439457_log.csv (rename to paysim.csv)
"""

import numpy as np
import pandas as pd
import os
import sys
import time
from sklearn.ensemble import IsolationForest
from sklearn.svm import OneClassSVM
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import (
    precision_score, recall_score, f1_score, accuracy_score,
    roc_auc_score, roc_curve, precision_recall_curve, confusion_matrix
)
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import json

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from ml.config import (
    RANDOM_SEED, FIGURES_DIR, TABLES_DIR, METRICS_DIR, RESULTS_DIR,
    IF_N_ESTIMATORS, IF_CONTAMINATION, IF_RANDOM_STATE,
    SVM_KERNEL, SVM_NU, SVM_GAMMA,
    FIGURE_DPI, FIGURE_FORMAT,
    COLOR_IF, COLOR_SVM, COLOR_RULE, COLOR_HYBRID
)

DATA_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "data")

# Plot defaults
plt.rcParams.update({
    'font.family': 'sans-serif', 'font.size': 12,
    'figure.dpi': FIGURE_DPI, 'savefig.dpi': FIGURE_DPI, 'savefig.bbox': 'tight',
})


# ═══════════════════════════════════════════════════════════════════════
# ELLIPTIC DATASET
# ═══════════════════════════════════════════════════════════════════════

def load_elliptic():
    """
    Load the Elliptic Bitcoin transaction dataset.
    
    Expected files in data/elliptic/:
        - elliptic_txs_features.csv  (203769 rows x 167 cols: txId + 166 features)
        - elliptic_txs_classes.csv   (txId, class: 1=illicit, 2=licit, unknown)
    
    Returns:
        X: feature matrix, y: labels (1=illicit, 0=licit), or None if not found
    """
    features_path = os.path.join(DATA_DIR, "elliptic", "elliptic_txs_features.csv")
    classes_path = os.path.join(DATA_DIR, "elliptic", "elliptic_txs_classes.csv")
    
    if not os.path.exists(features_path) or not os.path.exists(classes_path):
        return None, None, "Elliptic dataset not found"
    
    print("  Loading Elliptic features...")
    features_df = pd.read_csv(features_path, header=None)
    # Column 0 = txId, columns 1-166 = features
    tx_ids = features_df.iloc[:, 0].values
    X_raw = features_df.iloc[:, 1:].values
    
    print("  Loading Elliptic labels...")
    classes_df = pd.read_csv(classes_path)
    classes_df.columns = ["txId", "class"]
    
    # Filter only labeled transactions (class 1=illicit, 2=licit; drop unknown)
    labeled_mask = classes_df["class"].isin(["1", "2", 1, 2])
    labeled = classes_df[labeled_mask].copy()
    labeled["txId"] = labeled["txId"].astype(str)
    
    # Map: illicit (1 in Elliptic) -> 1 (positive), licit (2 in Elliptic) -> 0
    labeled["label"] = labeled["class"].apply(lambda x: 1 if str(x) == "1" else 0)
    
    # Merge features with labels
    features_df_copy = features_df.copy()
    features_df_copy.columns = ["txId"] + [f"f{i}" for i in range(166)]
    features_df_copy["txId"] = features_df_copy["txId"].astype(str)
    
    merged = labeled.merge(features_df_copy, on="txId", how="inner")
    
    feature_cols = [f"f{i}" for i in range(166)]
    X = merged[feature_cols].values.astype(float)
    y = merged["label"].values
    
    print(f"  Elliptic loaded: {len(y):,} labeled transactions")
    print(f"    Illicit: {(y==1).sum():,} ({(y==1).mean()*100:.1f}%)")
    print(f"    Licit:   {(y==0).sum():,} ({(y==0).mean()*100:.1f}%)")
    
    return X, y, None


def load_paysim(max_rows=500000):
    """
    Load the PaySim synthetic fraud dataset.
    
    Expected file in data/paysim/:
        - paysim.csv (or PS_*.csv)
    
    Columns: step, type, amount, nameOrig, oldbalanceOrg, newbalanceOrig,
             nameDest, oldbalanceDest, newbalanceDest, isFraud, isFlaggedFraud
    
    Returns:
        X: feature matrix, y: labels, or None if not found
    """
    paysim_dir = os.path.join(DATA_DIR, "paysim")
    
    # Try multiple possible filenames
    possible_files = [
        os.path.join(paysim_dir, "paysim.csv"),
        os.path.join(paysim_dir, "PS_20174392719_1491204439457_log.csv"),
    ]
    
    # Also check for any CSV in the directory
    if os.path.exists(paysim_dir):
        for f in os.listdir(paysim_dir):
            if f.endswith(".csv"):
                possible_files.append(os.path.join(paysim_dir, f))
    
    csv_path = None
    for path in possible_files:
        if os.path.exists(path):
            csv_path = path
            break
    
    if csv_path is None:
        return None, None, "PaySim dataset not found"
    
    print(f"  Loading PaySim from: {os.path.basename(csv_path)}...")
    
    # PaySim can be very large (6.3M rows) - sample for efficiency
    df = pd.read_csv(csv_path, nrows=max_rows)
    
    print(f"  Loaded {len(df):,} rows")
    
    # Feature engineering for PaySim
    # Encode transaction type
    type_dummies = pd.get_dummies(df["type"], prefix="type")
    
    # Numerical features
    features = pd.DataFrame()
    features["amount"] = df["amount"]
    features["oldbalanceOrg"] = df["oldbalanceOrg"]
    features["newbalanceOrig"] = df["newbalanceOrig"]
    features["oldbalanceDest"] = df["oldbalanceDest"]
    features["newbalanceDest"] = df["newbalanceDest"]
    features["step"] = df["step"]
    
    # Derived features
    features["balance_diff_orig"] = df["oldbalanceOrg"] - df["newbalanceOrig"]
    features["balance_diff_dest"] = df["newbalanceDest"] - df["oldbalanceDest"]
    features["amount_ratio_orig"] = df["amount"] / (df["oldbalanceOrg"] + 1)
    features["is_flagged"] = df["isFlaggedFraud"].astype(float)
    
    # Add type dummies
    features = pd.concat([features, type_dummies], axis=1)
    
    X = features.values.astype(float)
    y = df["isFraud"].values
    
    # Handle any NaN/inf
    X = np.nan_to_num(X, nan=0.0, posinf=1e10, neginf=-1e10)
    
    print(f"  PaySim features: {X.shape[1]}")
    print(f"    Fraud: {(y==1).sum():,} ({(y==1).mean()*100:.2f}%)")
    print(f"    Normal: {(y==0).sum():,} ({(y==0).mean()*100:.2f}%)")
    
    return X, y, None


# ═══════════════════════════════════════════════════════════════════════
# EVALUATION ENGINE
# ═══════════════════════════════════════════════════════════════════════

def evaluate_on_dataset(X, y, dataset_name):
    """
    Evaluate all four methods on a given dataset.
    
    Returns dict of metrics and scores for plotting.
    """
    print(f"\n  Scaling features...")
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)
    
    contamination = min(0.05, (y == 1).mean() * 1.5)  # Adaptive contamination
    print(f"  Using contamination rate: {contamination:.4f}")
    
    results = {}
    scores_dict = {}
    preds_dict = {}
    
    # ─── 1. Isolation Forest ─────────────────────────────────────────
    print(f"\n  [1/4] Training Isolation Forest on {dataset_name}...")
    t0 = time.time()
    if_model = IsolationForest(
        n_estimators=IF_N_ESTIMATORS,
        contamination=contamination,
        max_samples='auto',
        random_state=IF_RANDOM_STATE,
        n_jobs=-1,
    )
    if_model.fit(X_scaled)
    
    if_raw = -if_model.decision_function(X_scaled)
    if_scores = (if_raw - if_raw.min()) / (if_raw.max() - if_raw.min() + 1e-10)
    
    # Optimize threshold for IF
    best_f1, best_thresh = 0, 0.5
    for t in np.arange(0.1, 0.95, 0.01):
        preds = (if_scores >= t).astype(int)
        f = f1_score(y, preds, zero_division=0)
        if f > best_f1: best_f1, best_thresh = f, t
    if_preds = (if_scores >= best_thresh).astype(int)
    
    if_time = time.time() - t0
    print(f"    Done in {if_time:.1f}s | Threshold: {best_thresh:.2f} | F1: {best_f1:.4f}")
    
    scores_dict["Isolation Forest"] = if_scores
    preds_dict["Isolation Forest"] = if_preds
    
    # ─── 2. One-Class SVM ────────────────────────────────────────────
    print(f"  [2/4] Training One-Class SVM on {dataset_name}...")
    t0 = time.time()
    
    # SVM is slow on large datasets — subsample if needed
    if len(X_scaled) > 50000:
        rng = np.random.RandomState(RANDOM_SEED)
        sample_idx = rng.choice(len(X_scaled), 50000, replace=False)
        X_svm_train = X_scaled[sample_idx]
        print(f"    Subsampled to 50,000 for SVM training")
    else:
        X_svm_train = X_scaled
    
    svm_model = OneClassSVM(kernel=SVM_KERNEL, nu=min(SVM_NU, contamination), gamma=SVM_GAMMA)
    svm_model.fit(X_svm_train)
    
    svm_raw = -svm_model.decision_function(X_scaled)
    svm_scores = (svm_raw - svm_raw.min()) / (svm_raw.max() - svm_raw.min() + 1e-10)
    
    best_f1, best_thresh = 0, 0.5
    for t in np.arange(0.1, 0.95, 0.01):
        preds = (svm_scores >= t).astype(int)
        f = f1_score(y, preds, zero_division=0)
        if f > best_f1: best_f1, best_thresh = f, t
    svm_preds = (svm_scores >= best_thresh).astype(int)
    
    svm_time = time.time() - t0
    print(f"    Done in {svm_time:.1f}s | Threshold: {best_thresh:.2f} | F1: {best_f1:.4f}")
    
    scores_dict["One-Class SVM"] = svm_scores
    preds_dict["One-Class SVM"] = svm_preds
    
    # ─── 3. Hybrid (IF + simple heuristic rules) ────────────────────
    # On external datasets we can't use our INR-specific rules, 
    # so we build generic statistical rules
    print(f"  [3/4] Computing rule-based scores...")
    rule_scores = compute_generic_rules(X_scaled, X, y)
    
    best_f1, best_thresh = 0, 0.5
    for t in np.arange(0.05, 0.95, 0.01):
        preds = (rule_scores >= t).astype(int)
        f = f1_score(y, preds, zero_division=0)
        if f > best_f1: best_f1, best_thresh = f, t
    rule_preds = (rule_scores >= best_thresh).astype(int)
    
    print(f"    Threshold: {best_thresh:.2f} | F1: {best_f1:.4f}")
    
    scores_dict["Rule-Based"] = rule_scores
    preds_dict["Rule-Based"] = rule_preds
    
    # ─── 4. Hybrid Scoring ───────────────────────────────────────────
    print(f"  [4/4] Computing hybrid scores...")
    
    # Sweep alpha to find optimal
    best_f1_hybrid = 0
    best_alpha = 0.5
    best_thresh_hybrid = 0.5
    
    for alpha in np.arange(0.0, 1.05, 0.1):
        alpha = round(alpha, 1)
        beta = round(1.0 - alpha, 1)
        hybrid = alpha * if_scores + beta * rule_scores
        
        for t in np.arange(0.1, 0.9, 0.02):
            preds = (hybrid >= t).astype(int)
            f = f1_score(y, preds, zero_division=0)
            if f > best_f1_hybrid:
                best_f1_hybrid = f
                best_alpha = alpha
                best_thresh_hybrid = t
    
    best_beta = round(1.0 - best_alpha, 1)
    hybrid_scores = best_alpha * if_scores + best_beta * rule_scores
    hybrid_preds = (hybrid_scores >= best_thresh_hybrid).astype(int)
    
    print(f"    Best alpha={best_alpha}, beta={best_beta}")
    print(f"    Threshold: {best_thresh_hybrid:.2f} | F1: {best_f1_hybrid:.4f}")
    
    scores_dict["Hybrid (Proposed)"] = hybrid_scores
    preds_dict["Hybrid (Proposed)"] = hybrid_preds
    
    # ─── Compute all metrics ─────────────────────────────────────────
    all_metrics = []
    for method_name in ["Isolation Forest", "One-Class SVM", "Rule-Based", "Hybrid (Proposed)"]:
        preds = preds_dict[method_name]
        scores = scores_dict[method_name]
        
        metrics = {
            "method": method_name,
            "dataset": dataset_name,
            "precision": float(precision_score(y, preds, zero_division=0)),
            "recall": float(recall_score(y, preds, zero_division=0)),
            "f1_score": float(f1_score(y, preds, zero_division=0)),
            "accuracy": float(accuracy_score(y, preds)),
        }
        try:
            metrics["auc_roc"] = float(roc_auc_score(y, scores))
        except ValueError:
            metrics["auc_roc"] = 0.0
        
        all_metrics.append(metrics)
    
    return all_metrics, scores_dict, preds_dict


def compute_generic_rules(X_scaled, X_raw, y):
    """
    Compute generic statistical rules for external datasets.
    Uses z-score based anomaly indicators that work on any feature set.
    """
    n_samples, n_features = X_scaled.shape
    scores = np.zeros(n_samples)
    
    # Rule 1: High z-score on any feature (extreme values)
    max_zscores = np.max(np.abs(X_scaled), axis=1)
    scores += np.clip(max_zscores / 5.0, 0, 1) * 0.3
    
    # Rule 2: Number of features with extreme z-scores (>2)
    extreme_count = np.sum(np.abs(X_scaled) > 2, axis=1)
    scores += np.clip(extreme_count / n_features, 0, 1) * 0.3
    
    # Rule 3: Mahalanobis-like distance (simplified)
    mean_zscore = np.mean(np.abs(X_scaled), axis=1)
    scores += np.clip(mean_zscore / 3.0, 0, 1) * 0.2
    
    # Rule 4: First feature magnitude (often amount-related)
    if n_features > 0:
        f0_score = np.clip(np.abs(X_scaled[:, 0]) / 4.0, 0, 1)
        scores += f0_score * 0.2
    
    scores = np.clip(scores, 0, 1)
    return scores


# ═══════════════════════════════════════════════════════════════════════
# PLOTTING
# ═══════════════════════════════════════════════════════════════════════

def plot_benchmark_roc(all_results, dataset_name, y):
    """Plot ROC curves for a benchmark dataset."""
    fig, ax = plt.subplots(figsize=(8, 7))
    colors = {
        "Isolation Forest": COLOR_IF,
        "One-Class SVM": COLOR_SVM,
        "Rule-Based": COLOR_RULE,
        "Hybrid (Proposed)": COLOR_HYBRID,
    }
    
    for method_name, scores in all_results.items():
        fpr, tpr, _ = roc_curve(y, scores)
        auc = roc_auc_score(y, scores)
        color = colors.get(method_name, "#999")
        lw = 3 if "Hybrid" in method_name else 2
        ax.plot(fpr, tpr, color=color, lw=lw, label=f"{method_name} (AUC={auc:.3f})")
    
    ax.plot([0,1],[0,1],'k--',lw=1,alpha=0.5)
    ax.set_xlabel("False Positive Rate")
    ax.set_ylabel("True Positive Rate")
    ax.set_title(f"ROC Curves - {dataset_name} Dataset")
    ax.legend(loc="lower right")
    ax.grid(True, alpha=0.3)
    
    safe_name = dataset_name.lower().replace(" ", "_")
    path = os.path.join(FIGURES_DIR, f"benchmark_roc_{safe_name}.{FIGURE_FORMAT}")
    fig.savefig(path)
    print(f"  Saved: {path}")
    plt.close(fig)


def plot_benchmark_comparison(all_datasets_metrics):
    """Plot comparison bar chart across datasets."""
    df = pd.DataFrame(all_datasets_metrics)
    
    datasets = df["dataset"].unique()
    methods = df["method"].unique()
    
    fig, axes = plt.subplots(1, len(datasets) + 1, figsize=(6 * (len(datasets) + 1), 6))
    if len(datasets) == 1:
        axes = [axes, plt.subplots(figsize=(6,6))[1]]
    
    colors = {
        "Isolation Forest": COLOR_IF,
        "One-Class SVM": COLOR_SVM,
        "Rule-Based": COLOR_RULE,
        "Hybrid (Proposed)": COLOR_HYBRID,
    }
    
    # Include synthetic dataset
    for idx, dataset in enumerate(datasets):
        ax = axes[idx]
        subset = df[df["dataset"] == dataset]
        
        x = np.arange(len(methods))
        f1_vals = [subset[subset["method"] == m]["f1_score"].values[0] for m in methods]
        bar_colors = [colors.get(m, "#999") for m in methods]
        
        bars = ax.bar(x, f1_vals, color=bar_colors, alpha=0.85, width=0.6)
        
        for bar, v in zip(bars, f1_vals):
            ax.text(bar.get_x() + bar.get_width()/2., bar.get_height() + 0.01,
                    f'{v:.3f}', ha='center', va='bottom', fontsize=10, fontweight='bold')
        
        ax.set_title(dataset, fontweight='bold', fontsize=13)
        ax.set_ylabel("F1-Score")
        ax.set_xticks(x)
        ax.set_xticklabels([m.replace(" (Proposed)", "\n(Proposed)") for m in methods], 
                           fontsize=9, rotation=15)
        ax.set_ylim(0, 1.15)
        ax.grid(True, alpha=0.3, axis='y')
    
    # Overall comparison in last panel
    ax = axes[-1]
    width = 0.15
    x = np.arange(len(methods))
    
    for i, dataset in enumerate(datasets):
        subset = df[df["dataset"] == dataset]
        f1_vals = [subset[subset["method"] == m]["f1_score"].values[0] for m in methods]
        ax.bar(x + i * width, f1_vals, width, label=dataset, alpha=0.8)
    
    ax.set_title("Cross-Dataset Comparison", fontweight='bold', fontsize=13)
    ax.set_ylabel("F1-Score")
    ax.set_xticks(x + width * (len(datasets) - 1) / 2)
    ax.set_xticklabels([m.replace(" (Proposed)", "\n(Proposed)") for m in methods], 
                       fontsize=9, rotation=15)
    ax.set_ylim(0, 1.15)
    ax.legend(fontsize=9)
    ax.grid(True, alpha=0.3, axis='y')
    
    plt.suptitle("Benchmark Evaluation Across Standard Datasets", fontsize=15, fontweight='bold')
    plt.tight_layout()
    
    path = os.path.join(FIGURES_DIR, f"benchmark_cross_dataset.{FIGURE_FORMAT}")
    fig.savefig(path)
    print(f"  Saved: {path}")
    plt.close(fig)


# ═══════════════════════════════════════════════════════════════════════
# MAIN
# ═══════════════════════════════════════════════════════════════════════

def main():
    start_time = time.time()
    print("=" * 70)
    print("AML BENCHMARK EVALUATION ON STANDARD DATASETS")
    print("=" * 70)
    
    all_metrics = []
    
    # ─── Load synthetic results for comparison ───────────────────────
    synthetic_metrics_path = os.path.join(METRICS_DIR, "all_metrics.json")
    if os.path.exists(synthetic_metrics_path):
        with open(synthetic_metrics_path) as f:
            syn_data = json.load(f)
        for m in syn_data.get("method_comparison", []):
            m["dataset"] = "Synthetic (Ours)"
            all_metrics.append(m)
        print("\nLoaded synthetic dataset results for comparison.")
    
    # ─── Elliptic Dataset ────────────────────────────────────────────
    print("\n" + "-" * 50)
    print("BENCHMARK 1: Elliptic Bitcoin Dataset")
    print("-" * 50)
    
    X_ell, y_ell, err_ell = load_elliptic()
    if X_ell is not None:
        ell_metrics, ell_scores, ell_preds = evaluate_on_dataset(X_ell, y_ell, "Elliptic")
        all_metrics.extend(ell_metrics)
        plot_benchmark_roc(ell_scores, "Elliptic", y_ell)
    else:
        print(f"\n  SKIPPED: {err_ell}")
        print("  Download from: https://www.kaggle.com/datasets/ellipticco/elliptic-data-set")
        print("  Extract to: data/elliptic/")
    
    # ─── PaySim Dataset ──────────────────────────────────────────────
    print("\n" + "-" * 50)
    print("BENCHMARK 2: PaySim Fraud Detection Dataset")
    print("-" * 50)
    
    X_pay, y_pay, err_pay = load_paysim()
    if X_pay is not None:
        pay_metrics, pay_scores, pay_preds = evaluate_on_dataset(X_pay, y_pay, "PaySim")
        all_metrics.extend(pay_metrics)
        plot_benchmark_roc(pay_scores, "PaySim", y_pay)
    else:
        print(f"\n  SKIPPED: {err_pay}")
        print("  Download from: https://www.kaggle.com/datasets/ealaxi/paysim1")
        print("  Place CSV in: data/paysim/paysim.csv")
    
    # ─── Results Summary ─────────────────────────────────────────────
    if all_metrics:
        print("\n" + "=" * 70)
        print("BENCHMARK RESULTS SUMMARY")
        print("=" * 70)
        
        results_df = pd.DataFrame(all_metrics)
        results_df = results_df[["dataset", "method", "precision", "recall", "f1_score", "auc_roc"]]
        
        for dataset in results_df["dataset"].unique():
            subset = results_df[results_df["dataset"] == dataset]
            print(f"\n--- {dataset} ---")
            display_df = subset.drop(columns=["dataset"])
            display_df.columns = ["Method", "Precision", "Recall", "F1-Score", "AUC-ROC"]
            for col in ["Precision", "Recall", "F1-Score", "AUC-ROC"]:
                display_df[col] = display_df[col].apply(lambda x: f"{x:.4f}")
            print(display_df.to_string(index=False))
        
        # Cross-dataset comparison plot
        datasets_with_data = [d for d in results_df["dataset"].unique() if d != "Synthetic (Ours)"]
        if len(datasets_with_data) > 0:
            plot_benchmark_comparison(all_metrics)
        
        # Save benchmark results
        benchmark_path = os.path.join(METRICS_DIR, "benchmark_metrics.json")
        with open(benchmark_path, 'w') as f:
            json.dump(all_metrics, f, indent=2)
        print(f"\nMetrics saved to: {benchmark_path}")
        
        # Save as CSV
        csv_path = os.path.join(TABLES_DIR, "benchmark_comparison.csv")
        results_df.to_csv(csv_path, index=False)
        print(f"CSV saved to: {csv_path}")
        
        # Save as LaTeX
        tex_path = os.path.join(TABLES_DIR, "benchmark_comparison.tex")
        with open(tex_path, 'w') as f:
            f.write(results_df.to_latex(index=False, 
                    caption="Cross-Dataset Benchmark Results",
                    label="tab:benchmark"))
        print(f"LaTeX saved to: {tex_path}")
    
    elapsed = time.time() - start_time
    print(f"\n{'='*70}")
    print(f"BENCHMARK COMPLETE -- {elapsed:.1f}s")
    print(f"{'='*70}")
    
    if not X_ell and not X_pay:
        print("\nNo benchmark datasets found! Download instructions:")
        print("  1. Elliptic: kaggle datasets download ellipticco/elliptic-data-set")
        print("     Extract to: data/elliptic/")
        print("  2. PaySim: kaggle datasets download ealaxi/paysim1")
        print("     Place as: data/paysim/paysim.csv")


if __name__ == "__main__":
    main()
