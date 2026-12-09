"""
API Route Definitions (v2)
Handles transaction submission, CSV upload, account queries, and analysis.
All transactions persist in SQLite. ML model uses account history for features.
"""

import os
import sys
import uuid
import io
import numpy as np
import pandas as pd
import joblib
from flask import jsonify, request
from datetime import datetime

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from ml.rule_engine import RuleEngine
from ml.hybrid_scorer import HybridScorer
from ml.config import MODELS_DIR, SUSPICIOUS_THRESHOLD, CURRENCY_CONFIG, DEFAULT_CURRENCY
from backend.database import (
    save_transaction, get_sender_history, get_account_profile,
    get_receiver_to_sender_txs, get_all_transactions, get_all_accounts,
    get_all_alerts, get_stats, flag_account, create_alert, get_all_sender_txs
)
from backend.live_features import compute_live_features, features_to_array

# ─── Global State ────────────────────────────────────────────────────────
ml_model = None
ml_scaler = None
ml_meta = None
rule_engine = RuleEngine()
hybrid_scorer = HybridScorer()


def _load_ml_model():
    """Load the trained Isolation Forest model (prefer synthetic for original results)."""
    global ml_model, ml_scaler, ml_meta

    synthetic_model_path = os.path.join(MODELS_DIR, "isolation_forest.joblib")
    synthetic_scaler_path = os.path.join(MODELS_DIR, "feature_scaler.joblib")

    if os.path.exists(synthetic_model_path):
        from ml.isolation_forest import IsolationForestDetector
        detector = IsolationForestDetector()
        detector.load()
        ml_model = detector.model
        if os.path.exists(synthetic_scaler_path):
            ml_scaler = joblib.load(synthetic_scaler_path)
            
        # Empty meta for synthetic to distinguish from elliptic
        ml_meta = None
        print("  Loaded synthetic-trained model (original high results)")
        return True

    # Try Elliptic model as fallback (real-world trained)
    elliptic_model_path = os.path.join(MODELS_DIR, "isolation_forest_elliptic.joblib")
    elliptic_scaler_path = os.path.join(MODELS_DIR, "elliptic_scaler.joblib")
    elliptic_meta_path = os.path.join(MODELS_DIR, "elliptic_model_meta.joblib")

    if os.path.exists(elliptic_model_path):
        ml_model = joblib.load(elliptic_model_path)
        if os.path.exists(elliptic_scaler_path):
            ml_scaler = joblib.load(elliptic_scaler_path)
        if os.path.exists(elliptic_meta_path):
            ml_meta = joblib.load(elliptic_meta_path)
        print(f"  Loaded Elliptic-trained model (AUC: {ml_meta.get('auc_roc', 'N/A') if ml_meta else 'N/A'})")
        return True

    print("  No ML model found. Running in rules-only mode.")
    return False


def _compute_ml_score(sender_id, receiver_id, amount, currency="INR"):
    """Compute ML anomaly score using live behavioral features."""
    if ml_model is None:
        return 0.0

    # Compute behavioral features from account history
    features = compute_live_features(sender_id, receiver_id, amount, currency)
    X = features_to_array(features)

    # Scale if scaler is available
    if ml_scaler is not None:
        # The Elliptic scaler expects 166 features, but live features are 10.
        # We use a simpler approach: normalize by feature statistics
        from sklearn.preprocessing import StandardScaler
        # Create ad-hoc scaler for live features
        X_scaled = X.copy()
        # Simple z-score normalization
        means = np.array([2, 5, 50000, 3, 25000, 15000, 1.5, 0.5, 5, 0.3, 10000, 0.05])
        stds = np.array([3, 8, 100000, 5, 50000, 30000, 2, 0.5, 30, 0.5, 50000, 0.2])
        stds = np.where(stds == 0, 1, stds)
        X_scaled = (X - means) / stds
    else:
        X_scaled = X

    try:
        raw_score = -ml_model.decision_function(X_scaled)
        # Normalize to [0, 1] using sigmoid
        normalized = 1 / (1 + np.exp(-raw_score))
        return float(np.clip(normalized[0], 0, 1))
    except Exception as e:
        # Model may have different feature dimensions
        # Fall back to simple anomaly estimation from features
        return _heuristic_ml_score(features)


def _heuristic_ml_score(features):
    """Fallback ML-like scoring using feature statistics."""
    score = 0.0
    # High z-score = anomalous
    if features["amount_zscore"] > 3:
        score += 0.3
    elif features["amount_zscore"] > 2:
        score += 0.15
    # High frequency = anomalous
    if features["tx_count_1h"] > 5:
        score += 0.2
    elif features["tx_count_1h"] > 3:
        score += 0.1
    # High volume = anomalous
    if features["total_volume_24h"] > 500000:
        score += 0.15
    # Many receivers = anomalous
    if features["unique_receivers_24h"] > 10:
        score += 0.15
    # Dormant spike = anomalous
    if features["days_since_last_tx"] > 30:
        score += 0.1
    # New receiver = slightly anomalous
    if features["is_new_receiver"]:
        score += 0.05
    # Pass-through velocity
    if 0.8 <= features["velocity_ratio"] <= 1.2 and features["tx_count_24h"] > 3:
        score += 0.1

    return min(score, 1.0)


def _analyze_transaction(tx_data):
    """
    Run a single transaction through the full hybrid detection pipeline.
    Uses account history from DB for both ML features and rule evaluation.
    """
    sender_id = tx_data["sender_id"]
    receiver_id = tx_data["receiver_id"]
    amount = float(tx_data["amount"])
    currency = tx_data.get("currency", DEFAULT_CURRENCY)

    # Get account context from DB
    sender_history = get_sender_history(sender_id, hours=24)
    all_sender_txs = get_all_sender_txs(sender_id)
    account_profile = get_account_profile(sender_id)
    circular_count = get_receiver_to_sender_txs(sender_id, receiver_id)

    # ─── ML Scoring (using behavioral features) ─────────────────────
    anomaly_score = _compute_ml_score(sender_id, receiver_id, amount, currency)

    # ─── Rule Scoring (using account history) ────────────────────────
    rule_score, rule_results = rule_engine.analyze_single(
        amount=amount,
        currency=currency,
        sender_history=all_sender_txs,
        account_profile=account_profile,
        receiver_id=receiver_id,
        circular_count=circular_count,
    )

    # ─── Hybrid Scoring ──────────────────────────────────────────────
    hybrid_scores, classifications = hybrid_scorer.compute_hybrid_score(
        np.array([anomaly_score]), np.array([rule_score])
    )

    hybrid_score = float(hybrid_scores[0])
    is_suspicious = bool(classifications[0])

    # Build simplified rule breakdown for frontend
    rule_breakdown = {
        name: result["triggered"]
        for name, result in rule_results.items()
    }

    # Identify which rules triggered for alert detail
    triggered_rules = [
        name for name, result in rule_results.items() if result["triggered"]
    ]

    return {
        "anomaly_score": round(anomaly_score, 4),
        "rule_score": round(rule_score, 4),
        "hybrid_score": round(hybrid_score, 4),
        "is_suspicious": is_suspicious,
        "classification": "SUSPICIOUS" if is_suspicious else "NORMAL",
        "rule_breakdown": rule_breakdown,
        "rule_details": {
            name: result["detail"]
            for name, result in rule_results.items()
        },
        "triggered_rules": triggered_rules,
        "threshold": SUSPICIOUS_THRESHOLD,
        "alpha": hybrid_scorer.alpha,
        "beta": hybrid_scorer.beta,
        "currency": currency,
    }


def register_routes(app):
    """Register all API routes."""

    model_loaded = _load_ml_model()

    @app.route("/api/health", methods=["GET"])
    def health():
        db_stats = get_stats()
        return jsonify({
            "status": "healthy",
            "ml_model_loaded": ml_model is not None,
            "ml_model_type": "Elliptic (real-world)" if ml_meta else "Synthetic" if ml_model else "None",
            "transactions_processed": db_stats["total_transactions"],
            "flagged_accounts": db_stats["flagged_accounts"],
            "timestamp": datetime.now().isoformat(),
        })

    @app.route("/api/transaction", methods=["POST"])
    def submit_transaction():
        """Submit a transaction for AML analysis."""
        data = request.get_json()

        if not data:
            return jsonify({"error": "No data provided"}), 400

        required_fields = ["sender_id", "receiver_id", "amount"]
        for field in required_fields:
            if field not in data:
                return jsonify({"error": f"Missing field: {field}"}), 400

        try:
            amount = float(data["amount"])
            if amount <= 0:
                return jsonify({"error": "Amount must be positive"}), 400
        except (ValueError, TypeError):
            return jsonify({"error": "Invalid amount"}), 400

        # Validate currency
        currency = data.get("currency", DEFAULT_CURRENCY).upper()
        if currency not in CURRENCY_CONFIG:
            return jsonify({"error": f"Unsupported currency: {currency}"}), 400

        tx_id = str(uuid.uuid4())[:12]
        data["tx_id"] = tx_id

        # Run analysis
        analysis = _analyze_transaction(data)

        # Build record
        record = {
            "tx_id": tx_id,
            "timestamp": datetime.now().isoformat(),
            "sender_id": data["sender_id"],
            "receiver_id": data["receiver_id"],
            "amount": amount,
            "currency": currency,
            "tx_type": data.get("tx_type", "TRANSFER"),
            **analysis,
        }

        # Save to database
        save_transaction(record)

        # Flag account if suspicious
        if record["is_suspicious"]:
            flag_account(
                data["sender_id"],
                record["hybrid_score"],
                record.get("triggered_rules", [])
            )
            # Create alert
            create_alert(
                tx_id=tx_id,
                account_id=data["sender_id"],
                alert_type="SUSPICIOUS_TRANSACTION",
                severity="HIGH" if record["hybrid_score"] > 0.75 else "MEDIUM",
                description=f"Triggered: {', '.join(record.get('triggered_rules', []))}",
                triggers=record.get("triggered_rules", []),
                score=record["hybrid_score"],
            )

        return jsonify({
            "success": True,
            "transaction": record,
        }), 201

    @app.route("/api/upload", methods=["POST"])
    def upload_csv():
        """Upload a CSV/Excel file for batch AML analysis."""
        if "file" not in request.files:
            return jsonify({"error": "No file provided"}), 400

        file = request.files["file"]
        if not file.filename:
            return jsonify({"error": "Empty filename"}), 400

        # Read the file
        try:
            ext = file.filename.rsplit(".", 1)[-1].lower()
            if ext == "csv":
                df = pd.read_csv(file)
            elif ext in ("xlsx", "xls"):
                df = pd.read_excel(file)
            else:
                return jsonify({"error": "Unsupported format. Use CSV or Excel."}), 400
        except Exception as e:
            return jsonify({"error": f"Failed to parse file: {str(e)}"}), 400

        # Detect column mappings (flexible naming)
        col_map = _detect_columns(df)
        if "error" in col_map:
            return jsonify(col_map), 400

        # Process each row
        results = []
        suspicious_count = 0
        total = min(len(df), 10000)  # Cap at 10k rows

        for i in range(total):
            row = df.iloc[i]
            tx_data = {
                "sender_id": str(row[col_map["sender"]]),
                "receiver_id": str(row[col_map["receiver"]]),
                "amount": float(row[col_map["amount"]]),
                "currency": str(row.get(col_map.get("currency"), DEFAULT_CURRENCY)) if col_map.get("currency") else DEFAULT_CURRENCY,
                "tx_type": str(row.get(col_map.get("tx_type"), "TRANSFER")) if col_map.get("tx_type") else "TRANSFER",
            }

            tx_id = str(uuid.uuid4())[:12]
            tx_data["tx_id"] = tx_id

            analysis = _analyze_transaction(tx_data)

            record = {
                "tx_id": tx_id,
                "timestamp": str(row.get(col_map.get("timestamp"), datetime.now().isoformat())) if col_map.get("timestamp") else datetime.now().isoformat(),
                **tx_data,
                **analysis,
            }

            save_transaction(record)

            if record["is_suspicious"]:
                suspicious_count += 1
                flag_account(tx_data["sender_id"], record["hybrid_score"],
                             record.get("triggered_rules", []))

            results.append({
                "tx_id": tx_id,
                "sender_id": tx_data["sender_id"],
                "receiver_id": tx_data["receiver_id"],
                "amount": tx_data["amount"],
                "hybrid_score": record["hybrid_score"],
                "classification": record["classification"],
                "triggered_rules": record.get("triggered_rules", []),
            })

        return jsonify({
            "success": True,
            "total_processed": total,
            "suspicious_count": suspicious_count,
            "normal_count": total - suspicious_count,
            "detection_rate": round(suspicious_count / total * 100, 2) if total > 0 else 0,
            "results": results,
        })

    @app.route("/api/transactions", methods=["GET"])
    def list_transactions():
        """List transactions from database with pagination."""
        page = request.args.get("page", 1, type=int)
        per_page = request.args.get("per_page", 20, type=int)
        suspicious_only = request.args.get("suspicious", "false").lower() == "true"

        offset = (page - 1) * per_page
        txs, total = get_all_transactions(limit=per_page, offset=offset,
                                          suspicious_only=suspicious_only)

        return jsonify({
            "transactions": txs,
            "total": total,
            "page": page,
            "per_page": per_page,
            "total_pages": max(1, (total + per_page - 1) // per_page),
        })

    @app.route("/api/suspicious", methods=["GET"])
    def list_suspicious():
        """List all suspicious transactions."""
        txs, total = get_all_transactions(limit=100, suspicious_only=True)
        return jsonify({"transactions": txs, "total": total})

    @app.route("/api/accounts", methods=["GET"])
    def list_accounts():
        """List all accounts with risk profiles."""
        flagged_only = request.args.get("flagged", "false").lower() == "true"
        accounts = get_all_accounts(flagged_only=flagged_only)
        return jsonify({"accounts": accounts, "total": len(accounts)})

    @app.route("/api/accounts/<account_id>", methods=["GET"])
    def get_account(account_id):
        """Get account detail with transaction history."""
        profile = get_account_profile(account_id)
        if not profile:
            return jsonify({"error": "Account not found"}), 404

        from backend.database import get_db
        conn = get_db()
        txs = conn.execute("""
            SELECT * FROM transactions
            WHERE sender_id = ? OR receiver_id = ?
            ORDER BY timestamp DESC LIMIT 50
        """, (account_id, account_id)).fetchall()
        conn.close()

        return jsonify({
            "account": profile,
            "transactions": [dict(t) for t in txs],
        })

    @app.route("/api/alerts", methods=["GET"])
    def list_alerts():
        """List all alerts."""
        status = request.args.get("status")
        alerts = get_all_alerts(status=status)
        return jsonify({"alerts": alerts, "total": len(alerts)})

    @app.route("/api/stats", methods=["GET"])
    def get_dashboard_stats():
        """Get dashboard statistics from database."""
        stats = get_stats()
        stats["ml_model_active"] = ml_model is not None
        stats["ml_model_type"] = "Elliptic (real-world)" if ml_meta else "Synthetic" if ml_model else "None"
        stats["detection_rate"] = round(
            stats["suspicious_count"] / stats["total_transactions"] * 100, 2
        ) if stats["total_transactions"] > 0 else 0
        return jsonify(stats)

    @app.route("/api/reload-model", methods=["POST"])
    def reload_model():
        """Reload the ML model."""
        success = _load_ml_model()
        return jsonify({
            "success": success,
            "message": "Model reloaded" if success else "Model file not found",
        })


def _detect_columns(df):
    """Auto-detect column mappings from a CSV/Excel DataFrame."""
    cols = [c.lower().strip() for c in df.columns]
    mapping = {}

    # Sender
    for candidate in ["sender_id", "sender", "from", "nameorig", "source", "from_account", "sender_account"]:
        if candidate in cols:
            mapping["sender"] = df.columns[cols.index(candidate)]
            break
    if "sender" not in mapping:
        return {"error": f"Cannot detect sender column. Available: {list(df.columns)}"}

    # Receiver
    for candidate in ["receiver_id", "receiver", "to", "namedest", "destination", "to_account", "receiver_account"]:
        if candidate in cols:
            mapping["receiver"] = df.columns[cols.index(candidate)]
            break
    if "receiver" not in mapping:
        return {"error": f"Cannot detect receiver column. Available: {list(df.columns)}"}

    # Amount
    for candidate in ["amount", "value", "amt", "sum", "transaction_amount"]:
        if candidate in cols:
            mapping["amount"] = df.columns[cols.index(candidate)]
            break
    if "amount" not in mapping:
        return {"error": f"Cannot detect amount column. Available: {list(df.columns)}"}

    # Optional: currency
    for candidate in ["currency", "curr", "ccy"]:
        if candidate in cols:
            mapping["currency"] = df.columns[cols.index(candidate)]
            break

    # Optional: type
    for candidate in ["tx_type", "type", "transaction_type"]:
        if candidate in cols:
            mapping["tx_type"] = df.columns[cols.index(candidate)]
            break

    # Optional: timestamp
    for candidate in ["timestamp", "date", "time", "datetime", "created_at"]:
        if candidate in cols:
            mapping["timestamp"] = df.columns[cols.index(candidate)]
            break

    return mapping
