"""
Isolation Forest Anomaly Detection Module
Trains an Isolation Forest model on transaction features and produces normalized anomaly scores.
"""

import numpy as np
from sklearn.ensemble import IsolationForest
import joblib
import os

from ml.config import (
    IF_N_ESTIMATORS, IF_CONTAMINATION, IF_MAX_SAMPLES, IF_RANDOM_STATE,
    MODELS_DIR
)


class IsolationForestDetector:
    """Isolation Forest based anomaly detection for financial transactions."""
    
    def __init__(self, n_estimators=IF_N_ESTIMATORS, contamination=IF_CONTAMINATION,
                 max_samples=IF_MAX_SAMPLES, random_state=IF_RANDOM_STATE):
        self.model = IsolationForest(
            n_estimators=n_estimators,
            contamination=contamination,
            max_samples=max_samples,
            random_state=random_state,
            n_jobs=-1,
        )
        self.is_fitted = False
        
    def fit(self, X):
        """
        Fit the Isolation Forest on training data.
        
        Args:
            X: Feature matrix (n_samples, n_features)
        """
        print(f"Training Isolation Forest...")
        print(f"  Samples: {X.shape[0]:,} | Features: {X.shape[1]}")
        
        self.model.fit(X)
        self.is_fitted = True
        
        print(f"  Training complete.")
        return self
    
    def predict_scores(self, X):
        """
        Compute normalized anomaly scores.
        
        Uses decision_function() which returns the anomaly score of each sample.
        Lower scores = more anomalous in sklearn. We invert and normalize to [0, 1]
        where higher = more suspicious.
        
        Args:
            X: Feature matrix
            
        Returns:
            np.ndarray: Normalized anomaly scores in [0, 1]
        """
        if not self.is_fitted:
            raise RuntimeError("Model not fitted. Call fit() first.")
        
        # Raw scores: lower = more anomalous
        raw_scores = self.model.decision_function(X)
        
        # Invert: higher = more anomalous
        inverted = -raw_scores
        
        # Normalize to [0, 1]
        min_score = inverted.min()
        max_score = inverted.max()
        
        if max_score - min_score > 0:
            normalized = (inverted - min_score) / (max_score - min_score)
        else:
            normalized = np.zeros_like(inverted)
        
        return normalized
    
    def predict_labels(self, X):
        """
        Predict anomaly labels.
        
        Returns:
            np.ndarray: 1 for normal, -1 for anomaly (sklearn convention)
        """
        if not self.is_fitted:
            raise RuntimeError("Model not fitted. Call fit() first.")
        return self.model.predict(X)
    
    def save(self, filename="isolation_forest.joblib"):
        """Save the trained model to disk."""
        path = os.path.join(MODELS_DIR, filename)
        joblib.dump(self.model, path)
        print(f"  Model saved to: {path}")
    
    def load(self, filename="isolation_forest.joblib"):
        """Load a trained model from disk."""
        path = os.path.join(MODELS_DIR, filename)
        self.model = joblib.load(path)
        self.is_fitted = True
        print(f"  Model loaded from: {path}")
        return self


if __name__ == "__main__":
    # Quick test
    from ml.data_generator import generate_dataset
    from ml.feature_engineering import extract_features
    
    df = generate_dataset(n_transactions=2000, save=False)
    X, y, feature_names, scaler = extract_features(df)
    
    detector = IsolationForestDetector()
    detector.fit(X)
    
    scores = detector.predict_scores(X)
    print(f"\nAnomaly scores — min: {scores.min():.4f}, max: {scores.max():.4f}, mean: {scores.mean():.4f}")
    print(f"Scores > 0.5: {(scores > 0.5).sum()} / {len(scores)}")
