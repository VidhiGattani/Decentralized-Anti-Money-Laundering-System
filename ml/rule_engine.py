"""
Enhanced Rule-Based Risk Scoring Engine (v2)
Implements 10 AML rules using account behavioral history from the database.
Supports multi-currency thresholds (INR, USD, ETH, BTC).
"""

import numpy as np
import pandas as pd
from datetime import datetime, timedelta

from ml.config import (
    RULE_WEIGHTS, CURRENCY_CONFIG, DEFAULT_CURRENCY,
    RAPID_FREQUENCY_THRESHOLD, DEVIATION_SIGMA_THRESHOLD,
    MANY_RECIPIENTS_THRESHOLD, STRUCTURING_WINDOW_HOURS,
    DORMANT_DAYS_THRESHOLD, LAYERING_RATIO_MIN, LAYERING_RATIO_MAX,
)


class RuleEngine:
    """
    Enhanced rule-based AML risk scoring engine with 10 rules.
    Uses account history for behavioral detection (structuring, layering, etc).
    """

    def __init__(self, weights=None):
        self.weights = weights or RULE_WEIGHTS
        self.rule_names = list(self.weights.keys())

    def analyze_single(self, amount, currency, sender_history, account_profile,
                       receiver_id, circular_count):
        """
        Analyze a single transaction using account history context.

        Args:
            amount: Transaction amount
            currency: Currency code (INR, USD, ETH, BTC)
            sender_history: list of recent tx dicts from DB
            account_profile: dict with account stats (or None)
            receiver_id: Receiver account ID
            circular_count: # times receiver has sent back to sender

        Returns:
            float: total risk score [0, 1]
            dict: per-rule trigger details {rule_name: {"triggered": bool, "detail": str}}
        """
        cfg = CURRENCY_CONFIG.get(currency, CURRENCY_CONFIG[DEFAULT_CURRENCY])
        threshold = cfg["reporting_threshold"]
        struct_threshold = cfg["structuring_threshold"]
        round_amounts = cfg["round_amounts"]

        rule_results = {}

        # ─── Rule 1: Structuring (Smurfing) ─────────────────────────
        # Sender's total volume in 24h window > threshold but each tx < threshold
        recent_24h = [
            tx for tx in sender_history
            if _within_hours(tx.get("timestamp"), STRUCTURING_WINDOW_HOURS)
        ]
        total_volume = sum(tx.get("amount", 0) for tx in recent_24h) + amount
        all_below = all(tx.get("amount", 0) < threshold for tx in recent_24h) and amount < threshold
        structuring_triggered = total_volume >= threshold and all_below and len(recent_24h) >= 2
        rule_results["structuring"] = {
            "triggered": bool(structuring_triggered),
            "detail": f"24h volume: {total_volume:.0f}, count: {len(recent_24h)+1}, threshold: {threshold}"
        }

        # ─── Rule 2: Rapid Movement / Layering ─────────────────────
        # Income ~= outflow (pass-through account)
        if account_profile:
            total_in = account_profile.get("total_received", 0)
            total_out = account_profile.get("total_sent", 0) + amount
            if total_out > 0:
                ratio = total_in / total_out
                rapid_movement = (LAYERING_RATIO_MIN <= ratio <= LAYERING_RATIO_MAX
                                  and total_out > threshold * 0.5
                                  and account_profile.get("tx_count_sent", 0) >= 3)
            else:
                ratio = 0
                rapid_movement = False
        else:
            ratio = 0
            rapid_movement = False
        rule_results["rapid_movement"] = {
            "triggered": bool(rapid_movement),
            "detail": f"In/out ratio: {ratio:.2f}"
        }

        # ─── Rule 3: Dormant Account Spike ─────────────────────────
        if account_profile and account_profile.get("last_seen"):
            try:
                last_seen = datetime.fromisoformat(account_profile["last_seen"])
                days_idle = (datetime.now() - last_seen).total_seconds() / 86400
                dormant_spike = days_idle >= DORMANT_DAYS_THRESHOLD
            except (ValueError, TypeError):
                dormant_spike = False
                days_idle = 0
        else:
            dormant_spike = False
            days_idle = 0
        rule_results["dormant_spike"] = {
            "triggered": bool(dormant_spike),
            "detail": f"Days idle: {days_idle:.0f}"
        }

        # ─── Rule 4: Circular Trading ──────────────────────────────
        circular = circular_count > 0
        rule_results["circular_trading"] = {
            "triggered": bool(circular),
            "detail": f"Reverse txs from receiver: {circular_count}"
        }

        # ─── Rule 5: High Amount ───────────────────────────────────
        high_amount = amount >= threshold
        rule_results["high_amount"] = {
            "triggered": bool(high_amount),
            "detail": f"Amount: {amount}, threshold: {threshold}"
        }

        # ─── Rule 6: Round Amount ──────────────────────────────────
        is_round = False
        for r in round_amounts:
            if abs(amount - r) < r * 0.01:  # Within 1%
                is_round = True
                break
        if not is_round and amount > 0:
            # Check if divisible by a significant unit
            unit = threshold / 100
            if unit > 0 and amount % unit == 0 and amount >= unit * 10:
                is_round = True
        rule_results["round_amount"] = {
            "triggered": bool(is_round),
            "detail": f"Amount: {amount}"
        }

        # ─── Rule 7: High Deviation ────────────────────────────────
        if sender_history and len(sender_history) >= 3:
            amounts = [tx.get("amount", 0) for tx in sender_history]
            mean_amt = np.mean(amounts)
            std_amt = np.std(amounts)
            if std_amt > 0:
                zscore = abs((amount - mean_amt) / std_amt)
                high_dev = zscore > DEVIATION_SIGMA_THRESHOLD
            else:
                zscore = 0
                high_dev = amount > mean_amt * 3 if mean_amt > 0 else False
        else:
            zscore = 0
            high_dev = False
        rule_results["high_deviation"] = {
            "triggered": bool(high_dev),
            "detail": f"Z-score: {zscore:.2f}"
        }

        # ─── Rule 8: Rapid Frequency ──────────────────────────────
        recent_1h = [
            tx for tx in sender_history
            if _within_hours(tx.get("timestamp"), 1)
        ]
        rapid_freq = len(recent_1h) >= RAPID_FREQUENCY_THRESHOLD
        rule_results["rapid_frequency"] = {
            "triggered": bool(rapid_freq),
            "detail": f"Txs in last 1h: {len(recent_1h) + 1}"
        }

        # ─── Rule 9: Many Recipients ──────────────────────────────
        recent_24h_all = [
            tx for tx in sender_history
            if _within_hours(tx.get("timestamp"), 24)
        ]
        unique_receivers = set(tx.get("receiver_id", "") for tx in recent_24h_all)
        unique_receivers.add(receiver_id)
        many_recip = len(unique_receivers) > MANY_RECIPIENTS_THRESHOLD
        rule_results["many_recipients"] = {
            "triggered": bool(many_recip),
            "detail": f"Unique receivers 24h: {len(unique_receivers)}"
        }

        # ─── Rule 10: Just Below Threshold ────────────────────────
        just_below = struct_threshold <= amount < threshold
        rule_results["just_below_threshold"] = {
            "triggered": bool(just_below),
            "detail": f"Amount: {amount}, range: [{struct_threshold}, {threshold})"
        }

        # ─── Rule 11: Account Drained ─────────────────────────────
        estimated_balance = 0
        if account_profile:
            estimated_balance = account_profile.get("total_received", 0) - account_profile.get("total_sent", 0)
            
        if estimated_balance > 0:
            is_drained = amount >= estimated_balance * 0.95
        else:
            is_drained = False
            
        rule_results["account_drained"] = {
            "triggered": bool(is_drained),
            "detail": f"Amount: {amount}, Est Balance: {estimated_balance}"
        }

        # ─── Compute Weighted Score ───────────────────────────────
        total_score = 0.0
        for rule_name, result in rule_results.items():
            weight = self.weights.get(rule_name, 0)
            if result["triggered"]:
                total_score += weight

        total_score = min(total_score, 1.0)

        return total_score, rule_results

    def compute_scores(self, df, features_df=None, feature_names=None, X=None):
        """
        Batch scoring for DataFrame (backwards compatible with v1).
        Used by run_experiments.py for dataset-wide evaluation.
        """
        n = len(df)
        amounts = df["amount"].values
        cfg = CURRENCY_CONFIG.get(DEFAULT_CURRENCY, CURRENCY_CONFIG["INR"])
        threshold = cfg["reporting_threshold"]
        struct_threshold = cfg["structuring_threshold"]
        round_amounts_list = cfg["round_amounts"]

        rule_scores = {}

        # Rule 5: High Amount
        rule_scores["high_amount"] = (amounts >= threshold).astype(float)

        # Rule 6: Round Amount
        round_results = np.zeros(n)
        for i, amt in enumerate(amounts):
            for r in round_amounts_list:
                if abs(amt - r) < r * 0.01:
                    round_results[i] = 1.0
                    break
        rule_scores["round_amount"] = round_results

        # Rule 10: Just Below Threshold
        rule_scores["just_below_threshold"] = (
            (amounts >= struct_threshold) & (amounts < threshold)
        ).astype(float)

        # Rule 8: Rapid Frequency
        if features_df is not None and "tx_frequency_1h" in features_df.columns:
            rule_scores["rapid_frequency"] = (
                features_df["tx_frequency_1h"].values > RAPID_FREQUENCY_THRESHOLD
            ).astype(float)
        else:
            rule_scores["rapid_frequency"] = self._compute_rapid_frequency_batch(df)

        # Rule 7: High Deviation
        if features_df is not None and "amount_zscore" in features_df.columns:
            rule_scores["high_deviation"] = (
                np.abs(features_df["amount_zscore"].values) > DEVIATION_SIGMA_THRESHOLD
            ).astype(float)
        else:
            sender_means = df.groupby("sender_id")["amount"].transform("mean")
            sender_stds = df.groupby("sender_id")["amount"].transform("std").fillna(1)
            zscores = ((df["amount"] - sender_means) / sender_stds).values
            rule_scores["high_deviation"] = (np.abs(zscores) > DEVIATION_SIGMA_THRESHOLD).astype(float)

        # Rule 9: Many Recipients
        if features_df is not None and "unique_receivers_24h" in features_df.columns:
            rule_scores["many_recipients"] = (
                features_df["unique_receivers_24h"].values > MANY_RECIPIENTS_THRESHOLD
            ).astype(float)
        else:
            rule_scores["many_recipients"] = np.zeros(n)

        # Rules that require history (batch mode: estimate from DataFrame)
        # Rule 1: Structuring
        rule_scores["structuring"] = self._detect_structuring_batch(df, threshold)

        # Rules 2, 3, 4: set to zero in batch mode (no DB context)
        rule_scores["rapid_movement"] = np.zeros(n)
        rule_scores["dormant_spike"] = np.zeros(n)
        rule_scores["circular_trading"] = np.zeros(n)

        # Weighted sum
        if "oldbalanceOrg" in df.columns:
            rule_scores["account_drained"] = (
                (df["oldbalanceOrg"].values > 0) & (df["amount"].values >= df["oldbalanceOrg"].values * 0.95)
            ).astype(float)
        else:
            rule_scores["account_drained"] = np.zeros(n)

        # Weighted sum
        final_scores = np.zeros(n)
        for rule_name, scores in rule_scores.items():
            weight = self.weights.get(rule_name, 0)
            final_scores += weight * scores

        final_scores = np.clip(final_scores, 0, 1)

        # Convert to simple dict for backwards compat
        simple_rules = {k: v for k, v in rule_scores.items()}
        return final_scores, simple_rules

    def _detect_structuring_batch(self, df, threshold):
        """Detect structuring in batch by checking 24h aggregate per sender."""
        df = df.copy()
        df["timestamp"] = pd.to_datetime(df["timestamp"])
        df["orig_idx"] = np.arange(len(df))
        df["is_below"] = df["amount"] < threshold
        
        df = df.sort_values(["sender_id", "timestamp"]).reset_index(drop=True)
        grouped = df.groupby("sender_id")
        
        # Calculate rolling metrics over 24 hours per sender
        rolling_amt = grouped.rolling("24h", on="timestamp")["amount"].sum().reset_index(drop=True)
        rolling_count = grouped.rolling("24h", on="timestamp")["amount"].count().reset_index(drop=True)
        rolling_below = grouped.rolling("24h", on="timestamp")["is_below"].sum().reset_index(drop=True)
        
        df["structuring"] = ((rolling_amt >= threshold) & (rolling_below == rolling_count) & (rolling_count >= 3)).astype(float)
        return df.sort_values("orig_idx")["structuring"].values

    def _compute_rapid_frequency_batch(self, df):
        """Compute rapid frequency from raw DataFrame."""
        df = df.copy()
        df["timestamp"] = pd.to_datetime(df["timestamp"])
        df["orig_idx"] = np.arange(len(df))
        
        df = df.sort_values(["sender_id", "timestamp"]).reset_index(drop=True)
        grouped = df.groupby("sender_id")
        
        rolling_count = grouped.rolling("1h", on="timestamp")["amount"].count().reset_index(drop=True)
        
        df["rapid"] = (rolling_count > RAPID_FREQUENCY_THRESHOLD).astype(float)
        return df.sort_values("orig_idx")["rapid"].values


def _within_hours(timestamp_str, hours):
    """Check if a timestamp string is within the last N hours."""
    if not timestamp_str:
        return False
    try:
        ts = datetime.fromisoformat(str(timestamp_str))
        return (datetime.now() - ts).total_seconds() < hours * 3600
    except (ValueError, TypeError):
        return False
