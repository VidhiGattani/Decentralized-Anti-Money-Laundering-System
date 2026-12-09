"""
Live Feature Engineering for Real-Time Transaction Analysis.

Computes behavioral features from account history stored in the database,
giving the ML model real context about the sender's past behaviour —
not just the single transaction in isolation.
"""

import numpy as np
from datetime import datetime, timedelta
from backend.database import (
    get_sender_history, get_all_sender_txs, get_account_profile,
    get_receiver_to_sender_txs
)


def compute_live_features(sender_id, receiver_id, amount, currency="INR"):
    """
    Compute behavioral features for a live transaction using the sender's
    history from the database.

    Returns:
        dict: Feature name -> value mapping (10 features)
    """
    # Get sender's recent transactions
    recent_1h = get_sender_history(sender_id, hours=1)
    recent_24h = get_sender_history(sender_id, hours=24)
    all_txs = get_all_sender_txs(sender_id)
    profile = get_account_profile(sender_id)

    features = {}

    # ─── Feature 1: Transaction count in last 1 hour ────────────────
    features["tx_count_1h"] = len(recent_1h)

    # ─── Feature 2: Transaction count in last 24 hours ──────────────
    features["tx_count_24h"] = len(recent_24h)

    # ─── Feature 3: Total volume sent in last 24 hours ──────────────
    if recent_24h:
        features["total_volume_24h"] = sum(tx["amount"] for tx in recent_24h) + amount
    else:
        features["total_volume_24h"] = amount

    # ─── Feature 4: Unique receivers in last 24 hours ───────────────
    if recent_24h:
        receivers_24h = set(tx["receiver_id"] for tx in recent_24h)
        receivers_24h.add(receiver_id)
        features["unique_receivers_24h"] = len(receivers_24h)
    else:
        features["unique_receivers_24h"] = 1

    # ─── Feature 5: Average amount (historical) ─────────────────────
    if all_txs:
        amounts = [tx["amount"] for tx in all_txs]
        features["avg_amount_sender"] = np.mean(amounts)
    else:
        features["avg_amount_sender"] = amount  # First transaction

    # ─── Feature 6: Std deviation of amounts (historical) ───────────
    if len(all_txs) >= 2:
        amounts = [tx["amount"] for tx in all_txs]
        features["std_amount_sender"] = np.std(amounts)
    else:
        features["std_amount_sender"] = 0.0

    # ─── Feature 7: Amount z-score (vs sender's history) ────────────
    if features["std_amount_sender"] > 0:
        features["amount_zscore"] = abs(
            (amount - features["avg_amount_sender"]) / features["std_amount_sender"]
        )
    else:
        features["amount_zscore"] = 0.0

    # ─── Feature 8: Velocity ratio (inflow vs outflow, 14-day) ──────
    if profile:
        total_sent = profile.get("total_sent", 0) + amount
        total_received = profile.get("total_received", 0)
        if total_sent > 0:
            features["velocity_ratio"] = total_received / total_sent
        else:
            features["velocity_ratio"] = 0.0
    else:
        features["velocity_ratio"] = 0.0

    # ─── Feature 9: Days since last transaction ─────────────────────
    if profile and profile.get("last_seen"):
        try:
            last_seen = datetime.fromisoformat(profile["last_seen"])
            days_diff = (datetime.now() - last_seen).total_seconds() / 86400
            features["days_since_last_tx"] = days_diff
        except (ValueError, TypeError):
            features["days_since_last_tx"] = 0.0
    else:
        features["days_since_last_tx"] = 999.0  # New account

    # ─── Feature 10: Is new receiver (first time pair) ──────────────
    existing_txs_to_receiver = sum(
        1 for tx in all_txs if tx.get("receiver_id") == receiver_id
    )
    features["is_new_receiver"] = 1.0 if existing_txs_to_receiver == 0 else 0.0

    # ─── Feature 11 & 12: Balance Features (Live Estimate) ──────────
    if profile:
        est_balance = profile.get("total_received", 0) - profile.get("total_sent", 0)
    else:
        est_balance = 0.0

    features["balance_diff"] = est_balance - amount
    features["is_account_drained"] = 1.0 if (est_balance > 0 and amount >= est_balance * 0.95) else 0.0

    return features


def features_to_array(features):
    """Convert feature dict to a numpy array in consistent order."""
    feature_order = [
        "tx_count_1h", "tx_count_24h", "total_volume_24h",
        "unique_receivers_24h", "avg_amount_sender", "std_amount_sender",
        "amount_zscore", "velocity_ratio", "days_since_last_tx",
        "is_new_receiver", "balance_diff", "is_account_drained",
    ]
    return np.array([features.get(f, 0.0) for f in feature_order]).reshape(1, -1)


def get_feature_names():
    """Return the ordered list of live feature names."""
    return [
        "tx_count_1h", "tx_count_24h", "total_volume_24h",
        "unique_receivers_24h", "avg_amount_sender", "std_amount_sender",
        "amount_zscore", "velocity_ratio", "days_since_last_tx",
        "is_new_receiver", "balance_diff", "is_account_drained",
    ]
