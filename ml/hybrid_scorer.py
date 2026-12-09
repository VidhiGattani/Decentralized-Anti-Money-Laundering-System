"""
Hybrid Risk Scoring Module
Combines Isolation Forest anomaly scores with rule-based risk scores
using a weighted formula: S = αA + βR where α + β = 1
"""

import numpy as np

from ml.config import ALPHA, BETA, SUSPICIOUS_THRESHOLD


class HybridScorer:
    """
    Hybrid scoring that combines ML anomaly detection with rule-based scoring.
    
    S = α × A + β × R
    where:
        A = normalized anomaly score from Isolation Forest (or SVM)
        R = normalized risk score from rule-based engine
        α + β = 1
    """
    
    def __init__(self, alpha=ALPHA, beta=BETA, threshold=SUSPICIOUS_THRESHOLD):
        assert abs(alpha + beta - 1.0) < 1e-6, f"α + β must equal 1, got {alpha + beta}"
        self.alpha = alpha
        self.beta = beta
        self.threshold = threshold
    
    def compute_hybrid_score(self, anomaly_scores, rule_scores):
        """
        Compute the hybrid risk score.
        
        Args:
            anomaly_scores: Normalized ML anomaly scores in [0, 1]
            rule_scores: Normalized rule-based scores in [0, 1]
            
        Returns:
            hybrid_scores: Combined scores in [0, 1]
            classifications: Binary labels (1=suspicious, 0=normal)
        """
        anomaly_scores = np.asarray(anomaly_scores, dtype=float)
        rule_scores = np.asarray(rule_scores, dtype=float)
        
        # Weighted combination
        hybrid_scores = self.alpha * anomaly_scores + self.beta * rule_scores
        
        # Clip to [0, 1]
        hybrid_scores = np.clip(hybrid_scores, 0, 1)
        
        # Classification
        classifications = (hybrid_scores >= self.threshold).astype(int)
        
        return hybrid_scores, classifications
    
    def get_detailed_results(self, anomaly_scores, rule_scores, rule_details=None):
        """
        Get detailed results including component scores and classification.
        
        Args:
            anomaly_scores: ML anomaly scores
            rule_scores: Rule-based scores
            rule_details: Optional dict of per-rule scores
            
        Returns:
            dict with all scores and classifications
        """
        hybrid_scores, classifications = self.compute_hybrid_score(
            anomaly_scores, rule_scores
        )
        
        results = {
            "anomaly_scores": anomaly_scores,
            "rule_scores": rule_scores,
            "hybrid_scores": hybrid_scores,
            "classifications": classifications,
            "alpha": self.alpha,
            "beta": self.beta,
            "threshold": self.threshold,
            "n_suspicious": int(classifications.sum()),
            "n_normal": int(len(classifications) - classifications.sum()),
            "suspicious_rate": float(classifications.mean()),
        }
        
        if rule_details:
            results["rule_details"] = rule_details
        
        return results
    
    @staticmethod
    def sweep_alpha(anomaly_scores, rule_scores, y_true, 
                    alpha_range=None, threshold=SUSPICIOUS_THRESHOLD):
        """
        Sweep α values for ablation study.
        
        Args:
            anomaly_scores: ML scores
            rule_scores: Rule-based scores
            y_true: Ground truth labels
            alpha_range: List of α values to try
            threshold: Classification threshold
            
        Returns:
            List of dicts with α, β, and evaluation metrics for each setting
        """
        from sklearn.metrics import precision_score, recall_score, f1_score, roc_auc_score
        from ml.config import ABLATION_ALPHA_RANGE
        
        if alpha_range is None:
            alpha_range = ABLATION_ALPHA_RANGE
        
        results = []
        
        for alpha in alpha_range:
            beta = round(1.0 - alpha, 1)
            scorer = HybridScorer(alpha=alpha, beta=beta, threshold=threshold)
            hybrid_scores, predictions = scorer.compute_hybrid_score(
                anomaly_scores, rule_scores
            )
            
            # Compute metrics
            if predictions.sum() > 0 and (1 - predictions).sum() > 0:
                precision = precision_score(y_true, predictions, zero_division=0)
                recall = recall_score(y_true, predictions, zero_division=0)
                f1 = f1_score(y_true, predictions, zero_division=0)
                try:
                    auc = roc_auc_score(y_true, hybrid_scores)
                except ValueError:
                    auc = 0.0
            else:
                precision = recall = f1 = auc = 0.0
            
            results.append({
                "alpha": alpha,
                "beta": beta,
                "precision": precision,
                "recall": recall,
                "f1_score": f1,
                "auc_roc": auc,
                "n_suspicious": int(predictions.sum()),
            })
        
        return results


if __name__ == "__main__":
    # Quick test
    np.random.seed(42)
    n = 1000
    anomaly = np.random.uniform(0, 1, n)
    rule = np.random.uniform(0, 1, n)
    
    scorer = HybridScorer()
    results = scorer.get_detailed_results(anomaly, rule)
    
    print(f"Hybrid scoring results:")
    print(f"  α={results['alpha']}, β={results['beta']}, threshold={results['threshold']}")
    print(f"  Suspicious: {results['n_suspicious']} | Normal: {results['n_normal']}")
    print(f"  Suspicious rate: {results['suspicious_rate']*100:.2f}%")
