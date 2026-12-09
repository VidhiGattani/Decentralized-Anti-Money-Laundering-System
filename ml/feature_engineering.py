"""
Feature Engineering Module
Extracts behavioral features from raw transaction data for anomaly detection.
Produces a feature matrix suitable for Isolation Forest and One-Class SVM.
"""

import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler
import joblib
import os

from ml.config import (
    MODELS_DIR, HIGH_AMOUNT_THRESHOLD, ROUND_AMOUNTS, RANDOM_SEED
)


def compute_sender_statistics(df):
    """Compute per-sender historical statistics for deviation-based features."""
    sender_stats = df.groupby("sender_id")["amount"].agg(
        sender_mean="mean",
        sender_std="std",
        sender_count="count"
    ).reset_index()
    sender_stats["sender_std"] = sender_stats["sender_std"].fillna(0)
    return sender_stats


def extract_features(df, fit_scaler=True, scaler=None):
    """
    Extract engineered features from raw transaction data.
    
    Features:
    1. amount - Raw transaction amount (₹)
    2. amount_zscore - Z-score of amount relative to sender's history
    3. tx_frequency_1h - Number of transactions by sender in last 1 hour
    4. tx_frequency_24h - Number of transactions by sender in last 24 hours
    5. unique_receivers_24h - Unique receivers in sender's last 24 hours
    6. avg_amount_deviation - Absolute deviation from sender's mean amount
    7. time_since_last_tx - Seconds since sender's last transaction
    8. is_round_amount - Whether amount is a round number
    9. amount_to_threshold_ratio - Ratio of amount to high-value threshold
    10. is_high_amount - Binary flag for amounts above threshold
    
    Args:
        df: DataFrame with raw transactions
        fit_scaler: Whether to fit a new StandardScaler
        scaler: Pre-fitted scaler (used during inference)
        
    Returns:
        X: Feature matrix (np.ndarray)
        y: Labels (np.ndarray)
        feature_names: List of feature names
        scaler: Fitted StandardScaler
    """
    df = df.copy()
    df["timestamp"] = pd.to_datetime(df["timestamp"])
    df = df.sort_values("timestamp").reset_index(drop=True)
    
    # ─── Sender Statistics ───────────────────────────────────────────────
    sender_stats = compute_sender_statistics(df)
    df = df.merge(sender_stats, on="sender_id", how="left")
    
    # ─── Feature 1: Raw Amount ───────────────────────────────────────────
    features = pd.DataFrame()
    features["amount"] = df["amount"]
    
    # ─── Feature 2: Amount Z-Score ───────────────────────────────────────
    features["amount_zscore"] = np.where(
        df["sender_std"] > 0,
        (df["amount"] - df["sender_mean"]) / df["sender_std"],
        0
    )
    
    # ─── Feature 3 & 4: Transaction Frequency (1h and 24h) ──────────────
    times = df["timestamp"].values
    senders = df["sender_id"].values
    receivers = df["receiver_id"].values
    
    sender_txs = {}
    for i in range(len(df)):
        sender = senders[i]
        if sender not in sender_txs:
            sender_txs[sender] = []
        sender_txs[sender].append(i)
        
    tx_freq_1h = np.zeros(len(df))
    tx_freq_24h = np.zeros(len(df))
    unique_recv_24h = np.zeros(len(df))
    time_since_last = np.ones(len(df)) * 86400.0
    
    one_hour_ns = np.timedelta64(1, 'h').astype('timedelta64[ns]').astype(np.int64)
    twentyfour_h_ns = np.timedelta64(24, 'h').astype('timedelta64[ns]').astype(np.int64)
    time_ints = times.astype('datetime64[ns]').astype(np.int64)
    
    for sender, indices in sender_txs.items():
        idx_array = np.array(indices)
        t_arr = time_ints[idx_array]
        r_arr = receivers[idx_array]
        
        for i in range(len(idx_array)):
            current_time = t_arr[i]
            
            start_1h = current_time - one_hour_ns
            mask_1h = (t_arr < current_time) & (t_arr >= start_1h)
            
            start_24h = current_time - twentyfour_h_ns
            mask_24h = (t_arr < current_time) & (t_arr >= start_24h)
            
            orig_idx = idx_array[i]
            tx_freq_1h[orig_idx] = np.sum(mask_1h)
            tx_freq_24h[orig_idx] = np.sum(mask_24h)
            if np.sum(mask_24h) > 0:
                unique_recv_24h[orig_idx] = len(np.unique(r_arr[mask_24h]))
            else:
                unique_recv_24h[orig_idx] = 0
                
            if i > 0:
                last_time = t_arr[i-1]
                time_since_last[orig_idx] = max(0, (current_time - last_time) / 1e9)
                
    features["tx_frequency_1h"] = tx_freq_1h
    features["tx_frequency_24h"] = tx_freq_24h
    features["unique_receivers_24h"] = unique_recv_24h
    
    # ─── Feature 6: Average Amount Deviation ─────────────────────────────
    features["avg_amount_deviation"] = np.abs(df["amount"] - df["sender_mean"])
    
    # ─── Feature 7: Time Since Last Transaction ──────────────────────────
    features["time_since_last_tx"] = np.log1p(time_since_last)
    
    # ─── Feature 8: Round Amount Flag ────────────────────────────────────
    features["is_round_amount"] = df["amount"].apply(
        lambda x: 1 if any(abs(x - r) < 1000 for r in ROUND_AMOUNTS) or x % 10000 == 0 else 0
    )
    
    # ─── Feature 9: Amount to Threshold Ratio ────────────────────────────
    features["amount_to_threshold_ratio"] = df["amount"] / HIGH_AMOUNT_THRESHOLD
    
    # ─── Feature 10: High Amount Flag ────────────────────────────────────
    features["is_high_amount"] = (df["amount"] > HIGH_AMOUNT_THRESHOLD).astype(int)
    
    # ─── Feature 11 & 12: Balance Features ───────────────────────────────
    if "oldbalanceOrg" in df.columns:
        features["balance_diff"] = df["oldbalanceOrg"] - df["amount"]
        features["is_account_drained"] = (
            (df["oldbalanceOrg"] > 0) & (df["amount"] >= df["oldbalanceOrg"] * 0.95)
        ).astype(int)
    else:
        features["balance_diff"] = 0.0
        features["is_account_drained"] = 0.0
    
    # ─── Prepare output ──────────────────────────────────────────────────
    feature_names = list(features.columns)
    X = features.values
    y = df["is_laundering"].values if "is_laundering" in df.columns else None
    
    # ─── Scaling ─────────────────────────────────────────────────────────
    if fit_scaler:
        scaler = StandardScaler()
        X_scaled = scaler.fit_transform(X)
        # Save scaler
        scaler_path = os.path.join(MODELS_DIR, "feature_scaler.joblib")
        joblib.dump(scaler, scaler_path)
    elif scaler is not None:
        X_scaled = scaler.transform(X)
    else:
        X_scaled = X
    
    print(f"Feature extraction complete:")
    print(f"  Shape: {X_scaled.shape}")
    print(f"  Features: {feature_names}")
    
    return X_scaled, y, feature_names, scaler


if __name__ == "__main__":
    # Test feature extraction
    from ml.data_generator import generate_dataset
    
    df = generate_dataset(n_transactions=1000, save=False)
    X, y, feature_names, scaler = extract_features(df)
    print(f"\nFeature matrix shape: {X.shape}")
    print(f"Labels shape: {y.shape}")
    print(f"Positive labels: {y.sum()} / {len(y)}")
