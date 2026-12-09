"""
Evaluation Module
Comprehensive metrics computation and publication-quality visualization
for comparing Isolation Forest, Rule-Based, One-Class SVM, and Hybrid approaches.
"""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib
matplotlib.use('Agg')  # Non-interactive backend
import seaborn as sns
from sklearn.metrics import (
    precision_score, recall_score, f1_score, accuracy_score,
    roc_auc_score, roc_curve, precision_recall_curve,
    confusion_matrix, classification_report
)
import json
import os

from ml.config import (
    FIGURES_DIR, TABLES_DIR, METRICS_DIR,
    FIGURE_DPI, FIGURE_FORMAT,
    COLOR_NORMAL, COLOR_SUSPICIOUS, COLOR_HYBRID, COLOR_IF, COLOR_RULE, COLOR_SVM
)

# Set publication-quality plot defaults
plt.rcParams.update({
    'font.family': 'sans-serif',
    'font.size': 12,
    'axes.titlesize': 14,
    'axes.labelsize': 12,
    'xtick.labelsize': 10,
    'ytick.labelsize': 10,
    'legend.fontsize': 10,
    'figure.figsize': (10, 6),
    'figure.dpi': FIGURE_DPI,
    'savefig.dpi': FIGURE_DPI,
    'savefig.bbox': 'tight',
})


def compute_metrics(y_true, y_pred, scores=None, method_name="Method"):
    """
    Compute comprehensive evaluation metrics.
    
    Args:
        y_true: Ground truth labels
        y_pred: Predicted labels
        scores: Continuous scores (for AUC)
        method_name: Name of the method
        
    Returns:
        dict with all metrics
    """
    metrics = {
        "method": method_name,
        "precision": float(precision_score(y_true, y_pred, zero_division=0)),
        "recall": float(recall_score(y_true, y_pred, zero_division=0)),
        "f1_score": float(f1_score(y_true, y_pred, zero_division=0)),
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "true_positives": int(((y_pred == 1) & (y_true == 1)).sum()),
        "false_positives": int(((y_pred == 1) & (y_true == 0)).sum()),
        "true_negatives": int(((y_pred == 0) & (y_true == 0)).sum()),
        "false_negatives": int(((y_pred == 0) & (y_true == 1)).sum()),
    }
    
    if scores is not None:
        try:
            metrics["auc_roc"] = float(roc_auc_score(y_true, scores))
        except ValueError:
            metrics["auc_roc"] = 0.0
    
    return metrics


def compute_per_pattern_metrics(y_true, y_pred, laundering_types):
    """
    Compute detection rate per laundering pattern type.
    
    Args:
        y_true: Ground truth labels
        y_pred: Predicted labels
        laundering_types: Array of laundering type strings
        
    Returns:
        dict mapping pattern type to detection rate
    """
    results = {}
    unique_types = set(laundering_types)
    
    for ptype in unique_types:
        if ptype == "none":
            continue
        mask = laundering_types == ptype
        if mask.sum() > 0:
            detected = ((y_pred[mask] == 1) & (y_true[mask] == 1)).sum()
            total = (y_true[mask] == 1).sum()
            results[ptype] = {
                "detection_rate": float(detected / total) if total > 0 else 0.0,
                "detected": int(detected),
                "total": int(total),
            }
    
    return results


def plot_roc_curves(results_dict, y_true, save=True):
    """
    Plot overlaid ROC curves for all methods.
    
    Args:
        results_dict: Dict of {method_name: scores}
        y_true: Ground truth labels
    """
    fig, ax = plt.subplots(figsize=(8, 7))
    
    colors = {
        "Isolation Forest": COLOR_IF,
        "Rule-Based": COLOR_RULE,
        "One-Class SVM": COLOR_SVM,
        "Hybrid (Proposed)": COLOR_HYBRID,
    }
    
    for method_name, scores in results_dict.items():
        fpr, tpr, _ = roc_curve(y_true, scores)
        auc = roc_auc_score(y_true, scores)
        color = colors.get(method_name, "#999999")
        linewidth = 3 if "Hybrid" in method_name else 2
        ax.plot(fpr, tpr, color=color, lw=linewidth, 
                label=f"{method_name} (AUC = {auc:.3f})")
    
    ax.plot([0, 1], [0, 1], 'k--', lw=1, alpha=0.5, label="Random Baseline")
    ax.set_xlabel("False Positive Rate")
    ax.set_ylabel("True Positive Rate")
    ax.set_title("ROC Curves — Method Comparison")
    ax.legend(loc="lower right")
    ax.grid(True, alpha=0.3)
    
    if save:
        path = os.path.join(FIGURES_DIR, f"roc_curves.{FIGURE_FORMAT}")
        fig.savefig(path)
        print(f"  Saved: {path}")
    plt.close(fig)


def plot_precision_recall_curves(results_dict, y_true, save=True):
    """Plot overlaid Precision-Recall curves."""
    fig, ax = plt.subplots(figsize=(8, 7))
    
    colors = {
        "Isolation Forest": COLOR_IF,
        "Rule-Based": COLOR_RULE,
        "One-Class SVM": COLOR_SVM,
        "Hybrid (Proposed)": COLOR_HYBRID,
    }
    
    for method_name, scores in results_dict.items():
        precision, recall, _ = precision_recall_curve(y_true, scores)
        color = colors.get(method_name, "#999999")
        linewidth = 3 if "Hybrid" in method_name else 2
        ax.plot(recall, precision, color=color, lw=linewidth, label=method_name)
    
    ax.set_xlabel("Recall")
    ax.set_ylabel("Precision")
    ax.set_title("Precision-Recall Curves — Method Comparison")
    ax.legend(loc="upper right")
    ax.grid(True, alpha=0.3)
    
    if save:
        path = os.path.join(FIGURES_DIR, f"precision_recall_curves.{FIGURE_FORMAT}")
        fig.savefig(path)
        print(f"  Saved: {path}")
    plt.close(fig)


def plot_confusion_matrices(all_metrics, y_true_dict, y_pred_dict, save=True):
    """Plot confusion matrices for all methods in a grid."""
    methods = list(y_pred_dict.keys())
    n_methods = len(methods)
    
    fig, axes = plt.subplots(1, n_methods, figsize=(5 * n_methods, 5))
    if n_methods == 1:
        axes = [axes]
    
    for ax, method_name in zip(axes, methods):
        y_true = y_true_dict[method_name]
        y_pred = y_pred_dict[method_name]
        cm = confusion_matrix(y_true, y_pred)
        
        # Normalized confusion matrix
        cm_normalized = cm.astype('float') / cm.sum(axis=1)[:, np.newaxis]
        
        sns.heatmap(cm_normalized, annot=True, fmt='.2%', cmap='Blues',
                    xticklabels=['Normal', 'Suspicious'],
                    yticklabels=['Normal', 'Suspicious'],
                    ax=ax, cbar=False)
        ax.set_title(method_name, fontsize=12, fontweight='bold')
        ax.set_ylabel('Actual')
        ax.set_xlabel('Predicted')
    
    plt.suptitle("Confusion Matrices — Normalized", fontsize=14, fontweight='bold')
    plt.tight_layout()
    
    if save:
        path = os.path.join(FIGURES_DIR, f"confusion_matrices.{FIGURE_FORMAT}")
        fig.savefig(path)
        print(f"  Saved: {path}")
    plt.close(fig)


def plot_score_distributions(results_dict, y_true, save=True):
    """Plot score distributions for suspicious vs normal transactions."""
    methods = list(results_dict.keys())
    n_methods = len(methods)
    
    fig, axes = plt.subplots(1, n_methods, figsize=(5 * n_methods, 5))
    if n_methods == 1:
        axes = [axes]
    
    for ax, method_name in zip(axes, methods):
        scores = results_dict[method_name]
        
        ax.hist(scores[y_true == 0], bins=50, alpha=0.6, color=COLOR_NORMAL,
                label='Normal', density=True)
        ax.hist(scores[y_true == 1], bins=50, alpha=0.6, color=COLOR_SUSPICIOUS,
                label='Suspicious', density=True)
        
        ax.set_title(method_name, fontsize=12, fontweight='bold')
        ax.set_xlabel('Risk Score')
        ax.set_ylabel('Density')
        ax.legend()
        ax.grid(True, alpha=0.3)
    
    plt.suptitle("Score Distributions — Normal vs Suspicious", fontsize=14, fontweight='bold')
    plt.tight_layout()
    
    if save:
        path = os.path.join(FIGURES_DIR, f"score_distributions.{FIGURE_FORMAT}")
        fig.savefig(path)
        print(f"  Saved: {path}")
    plt.close(fig)


def plot_per_pattern_detection(pattern_results_dict, save=True):
    """Plot detection rates per laundering pattern type for each method."""
    methods = list(pattern_results_dict.keys())
    all_patterns = set()
    for results in pattern_results_dict.values():
        all_patterns.update(results.keys())
    patterns = sorted(all_patterns)
    
    fig, ax = plt.subplots(figsize=(12, 6))
    
    x = np.arange(len(patterns))
    width = 0.8 / len(methods)
    colors = {
        "Isolation Forest": COLOR_IF,
        "Rule-Based": COLOR_RULE,
        "One-Class SVM": COLOR_SVM,
        "Hybrid (Proposed)": COLOR_HYBRID,
    }
    
    for i, method_name in enumerate(methods):
        rates = [pattern_results_dict[method_name].get(p, {}).get("detection_rate", 0) 
                 for p in patterns]
        color = colors.get(method_name, "#999999")
        bars = ax.bar(x + i * width, rates, width, label=method_name, color=color, alpha=0.85)
        
        # Add value labels
        for bar, rate in zip(bars, rates):
            ax.text(bar.get_x() + bar.get_width()/2., bar.get_height() + 0.02,
                    f'{rate:.0%}', ha='center', va='bottom', fontsize=9)
    
    ax.set_xlabel("Laundering Pattern Type")
    ax.set_ylabel("Detection Rate")
    ax.set_title("Detection Rate by Laundering Pattern Type")
    ax.set_xticks(x + width * (len(methods) - 1) / 2)
    ax.set_xticklabels([p.replace('_', ' ').title() for p in patterns], rotation=15)
    ax.legend()
    ax.set_ylim(0, 1.15)
    ax.grid(True, alpha=0.3, axis='y')
    
    if save:
        path = os.path.join(FIGURES_DIR, f"per_pattern_detection.{FIGURE_FORMAT}")
        fig.savefig(path)
        print(f"  Saved: {path}")
    plt.close(fig)


def plot_ablation_study(ablation_results, save=True):
    """Plot F1 score vs. α for the ablation study."""
    df = pd.DataFrame(ablation_results)
    
    fig, ax = plt.subplots(figsize=(10, 6))
    
    ax.plot(df["alpha"], df["f1_score"], 'o-', color=COLOR_HYBRID, lw=2.5, 
            markersize=8, label="F1-Score")
    ax.plot(df["alpha"], df["precision"], 's--', color=COLOR_IF, lw=1.5, 
            markersize=6, alpha=0.7, label="Precision")
    ax.plot(df["alpha"], df["recall"], '^--', color=COLOR_RULE, lw=1.5, 
            markersize=6, alpha=0.7, label="Recall")
    
    # Mark best F1
    best_idx = df["f1_score"].idxmax()
    best_alpha = df.loc[best_idx, "alpha"]
    best_f1 = df.loc[best_idx, "f1_score"]
    ax.axvline(x=best_alpha, color='red', linestyle=':', alpha=0.5)
    ax.annotate(f'Best α={best_alpha:.1f}\nF1={best_f1:.3f}',
                xy=(best_alpha, best_f1), xytext=(best_alpha + 0.1, best_f1 - 0.05),
                fontsize=11, fontweight='bold',
                arrowprops=dict(arrowstyle='->', color='red'))
    
    ax.set_xlabel("α (Weight for ML Anomaly Score)")
    ax.set_ylabel("Score")
    ax.set_title("Ablation Study: Effect of α on Detection Performance\n(β = 1 − α)")
    ax.legend()
    ax.grid(True, alpha=0.3)
    ax.set_xlim(-0.05, 1.05)
    
    if save:
        path = os.path.join(FIGURES_DIR, f"ablation_study.{FIGURE_FORMAT}")
        fig.savefig(path)
        print(f"  Saved: {path}")
    plt.close(fig)


def generate_comparison_table(all_metrics, save=True):
    """Generate a comparison table of all methods."""
    df = pd.DataFrame(all_metrics)
    df = df[["method", "precision", "recall", "f1_score", "auc_roc", "accuracy"]]
    df.columns = ["Method", "Precision", "Recall", "F1-Score", "AUC-ROC", "Accuracy"]
    
    # Format as percentages
    for col in ["Precision", "Recall", "F1-Score", "AUC-ROC", "Accuracy"]:
        df[col] = df[col].apply(lambda x: f"{x:.4f}")
    
    print("\n" + "="*70)
    print("METHOD COMPARISON TABLE")
    print("="*70)
    print(df.to_string(index=False))
    print("="*70)
    
    if save:
        # Save as CSV
        csv_path = os.path.join(TABLES_DIR, "comparison_table.csv")
        df.to_csv(csv_path, index=False)
        
        # Save as LaTeX
        latex_path = os.path.join(TABLES_DIR, "comparison_table.tex")
        with open(latex_path, 'w') as f:
            f.write(df.to_latex(index=False, caption="Method Comparison Results",
                               label="tab:comparison"))
        
        print(f"  Saved: {csv_path}")
        print(f"  Saved: {latex_path}")
    
    return df


def save_all_metrics(all_metrics, ablation_results=None, pattern_results=None):
    """Save all metrics to JSON for reproducibility."""
    output = {
        "method_comparison": all_metrics,
    }
    
    if ablation_results:
        output["ablation_study"] = ablation_results
    
    if pattern_results:
        output["per_pattern_detection"] = pattern_results
    
    path = os.path.join(METRICS_DIR, "all_metrics.json")
    with open(path, 'w') as f:
        json.dump(output, f, indent=2)
    
    print(f"  Metrics saved to: {path}")
