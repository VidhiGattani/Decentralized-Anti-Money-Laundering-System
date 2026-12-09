"""
SQLite Database for AML Shield.
Stores transactions, account profiles, and alerts persistently.
"""

import sqlite3
import os
import json
from datetime import datetime, timedelta

DB_PATH = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "data", "aml_shield.db")


def get_db():
    """Get a database connection with row factory."""
    conn = sqlite3.connect(DB_PATH)
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA journal_mode=WAL")
    conn.execute("PRAGMA foreign_keys=ON")
    return conn


def init_db():
    """Initialize database tables."""
    conn = get_db()
    c = conn.cursor()

    c.execute("""
        CREATE TABLE IF NOT EXISTS transactions (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            tx_id TEXT UNIQUE NOT NULL,
            timestamp TEXT NOT NULL,
            sender_id TEXT NOT NULL,
            receiver_id TEXT NOT NULL,
            amount REAL NOT NULL,
            currency TEXT DEFAULT 'INR',
            tx_type TEXT DEFAULT 'TRANSFER',
            anomaly_score REAL DEFAULT 0,
            rule_score REAL DEFAULT 0,
            hybrid_score REAL DEFAULT 0,
            is_suspicious INTEGER DEFAULT 0,
            classification TEXT DEFAULT 'NORMAL',
            rule_breakdown TEXT DEFAULT '{}',
            blockchain_tx_hash TEXT,
            created_at TEXT DEFAULT CURRENT_TIMESTAMP
        )
    """)

    c.execute("""
        CREATE TABLE IF NOT EXISTS accounts (
            account_id TEXT PRIMARY KEY,
            total_sent REAL DEFAULT 0,
            total_received REAL DEFAULT 0,
            tx_count_sent INTEGER DEFAULT 0,
            tx_count_received INTEGER DEFAULT 0,
            unique_receivers INTEGER DEFAULT 0,
            unique_senders INTEGER DEFAULT 0,
            first_seen TEXT,
            last_seen TEXT,
            risk_score REAL DEFAULT 0,
            is_flagged INTEGER DEFAULT 0,
            flag_reasons TEXT DEFAULT '[]',
            updated_at TEXT DEFAULT CURRENT_TIMESTAMP
        )
    """)

    c.execute("""
        CREATE TABLE IF NOT EXISTS alerts (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            tx_id TEXT NOT NULL,
            account_id TEXT NOT NULL,
            alert_type TEXT NOT NULL,
            severity TEXT DEFAULT 'MEDIUM',
            description TEXT,
            rule_triggers TEXT DEFAULT '[]',
            hybrid_score REAL DEFAULT 0,
            status TEXT DEFAULT 'OPEN',
            created_at TEXT DEFAULT CURRENT_TIMESTAMP,
            FOREIGN KEY (tx_id) REFERENCES transactions(tx_id)
        )
    """)

    # Indices for fast lookups
    c.execute("CREATE INDEX IF NOT EXISTS idx_tx_sender ON transactions(sender_id)")
    c.execute("CREATE INDEX IF NOT EXISTS idx_tx_receiver ON transactions(receiver_id)")
    c.execute("CREATE INDEX IF NOT EXISTS idx_tx_timestamp ON transactions(timestamp)")
    c.execute("CREATE INDEX IF NOT EXISTS idx_tx_suspicious ON transactions(is_suspicious)")
    c.execute("CREATE INDEX IF NOT EXISTS idx_alerts_status ON alerts(status)")

    conn.commit()
    conn.close()
    print(f"  Database initialized at: {DB_PATH}")


def save_transaction(tx):
    """Save a transaction record to the database."""
    conn = get_db()
    try:
        conn.execute("""
            INSERT OR REPLACE INTO transactions 
            (tx_id, timestamp, sender_id, receiver_id, amount, currency, tx_type,
             anomaly_score, rule_score, hybrid_score, is_suspicious, classification,
             rule_breakdown, blockchain_tx_hash)
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
        """, (
            tx["tx_id"], tx.get("timestamp", datetime.now().isoformat()),
            tx["sender_id"], tx["receiver_id"], tx["amount"],
            tx.get("currency", "INR"), tx.get("tx_type", "TRANSFER"),
            tx.get("anomaly_score", 0), tx.get("rule_score", 0),
            tx.get("hybrid_score", 0), int(tx.get("is_suspicious", False)),
            tx.get("classification", "NORMAL"),
            json.dumps(tx.get("rule_breakdown", {})),
            tx.get("blockchain_tx_hash"),
        ))
        conn.commit()

        # Update account profiles
        _update_account(conn, tx["sender_id"], tx, is_sender=True)
        _update_account(conn, tx["receiver_id"], tx, is_sender=False)
        conn.commit()
    finally:
        conn.close()


def _update_account(conn, account_id, tx, is_sender):
    """Update or create an account profile."""
    now = tx.get("timestamp", datetime.now().isoformat())

    existing = conn.execute(
        "SELECT * FROM accounts WHERE account_id = ?", (account_id,)
    ).fetchone()

    if existing is None:
        conn.execute("""
            INSERT INTO accounts (account_id, total_sent, total_received,
                tx_count_sent, tx_count_received, first_seen, last_seen, updated_at)
            VALUES (?, ?, ?, ?, ?, ?, ?, ?)
        """, (
            account_id,
            tx["amount"] if is_sender else 0,
            tx["amount"] if not is_sender else 0,
            1 if is_sender else 0,
            1 if not is_sender else 0,
            now, now, now
        ))
    else:
        if is_sender:
            conn.execute("""
                UPDATE accounts SET total_sent = total_sent + ?,
                    tx_count_sent = tx_count_sent + 1,
                    last_seen = ?, updated_at = ?
                WHERE account_id = ?
            """, (tx["amount"], now, now, account_id))
        else:
            conn.execute("""
                UPDATE accounts SET total_received = total_received + ?,
                    tx_count_received = tx_count_received + 1,
                    last_seen = ?, updated_at = ?
                WHERE account_id = ?
            """, (tx["amount"], now, now, account_id))

    # Update unique receivers/senders count
    if is_sender:
        unique_count = conn.execute(
            "SELECT COUNT(DISTINCT receiver_id) FROM transactions WHERE sender_id = ?",
            (account_id,)
        ).fetchone()[0]
        conn.execute(
            "UPDATE accounts SET unique_receivers = ? WHERE account_id = ?",
            (unique_count, account_id)
        )


def flag_account(account_id, risk_score, reasons):
    """Flag an account as suspicious."""
    conn = get_db()
    try:
        conn.execute("""
            UPDATE accounts SET is_flagged = 1, risk_score = ?,
                flag_reasons = ?, updated_at = ?
            WHERE account_id = ?
        """, (risk_score, json.dumps(reasons), datetime.now().isoformat(), account_id))
        conn.commit()
    finally:
        conn.close()


def create_alert(tx_id, account_id, alert_type, severity, description, triggers, score):
    """Create an alert for investigation."""
    conn = get_db()
    try:
        conn.execute("""
            INSERT INTO alerts (tx_id, account_id, alert_type, severity,
                description, rule_triggers, hybrid_score)
            VALUES (?, ?, ?, ?, ?, ?, ?)
        """, (tx_id, account_id, alert_type, severity, description,
              json.dumps(triggers), score))
        conn.commit()
    finally:
        conn.close()


def get_sender_history(sender_id, hours=24):
    """Get a sender's recent transactions for behavioral analysis."""
    conn = get_db()
    try:
        cutoff = (datetime.now() - timedelta(hours=hours)).isoformat()
        rows = conn.execute("""
            SELECT * FROM transactions
            WHERE sender_id = ? AND timestamp >= ?
            ORDER BY timestamp DESC
        """, (sender_id, cutoff)).fetchall()
        return [dict(r) for r in rows]
    finally:
        conn.close()


def get_account_profile(account_id):
    """Get an account's full profile."""
    conn = get_db()
    try:
        row = conn.execute(
            "SELECT * FROM accounts WHERE account_id = ?", (account_id,)
        ).fetchone()
        return dict(row) if row else None
    finally:
        conn.close()


def get_all_sender_txs(sender_id):
    """Get ALL transactions sent by an account (for ML features)."""
    conn = get_db()
    try:
        rows = conn.execute("""
            SELECT amount, timestamp, receiver_id FROM transactions
            WHERE sender_id = ?
            ORDER BY timestamp DESC
        """, (sender_id,)).fetchall()
        return [dict(r) for r in rows]
    finally:
        conn.close()


def get_receiver_to_sender_txs(sender_id, receiver_id):
    """Check if receiver has ever sent money back to sender (circular)."""
    conn = get_db()
    try:
        row = conn.execute("""
            SELECT COUNT(*) as cnt FROM transactions
            WHERE sender_id = ? AND receiver_id = ?
        """, (receiver_id, sender_id)).fetchone()
        return row["cnt"] if row else 0
    finally:
        conn.close()


def get_all_transactions(limit=100, offset=0, suspicious_only=False):
    """Get transactions with pagination."""
    conn = get_db()
    try:
        where = "WHERE is_suspicious = 1" if suspicious_only else ""
        rows = conn.execute(f"""
            SELECT * FROM transactions {where}
            ORDER BY timestamp DESC LIMIT ? OFFSET ?
        """, (limit, offset)).fetchall()
        total = conn.execute(
            f"SELECT COUNT(*) FROM transactions {where}"
        ).fetchone()[0]
        return [dict(r) for r in rows], total
    finally:
        conn.close()


def get_all_accounts(flagged_only=False):
    """Get all account profiles."""
    conn = get_db()
    try:
        where = "WHERE is_flagged = 1" if flagged_only else ""
        rows = conn.execute(f"""
            SELECT * FROM accounts {where}
            ORDER BY risk_score DESC
        """).fetchall()
        return [dict(r) for r in rows]
    finally:
        conn.close()


def get_all_alerts(status=None):
    """Get all alerts."""
    conn = get_db()
    try:
        where = f"WHERE status = '{status}'" if status else ""
        rows = conn.execute(f"""
            SELECT * FROM alerts {where}
            ORDER BY created_at DESC
        """).fetchall()
        return [dict(r) for r in rows]
    finally:
        conn.close()


def get_stats():
    """Get dashboard statistics from database."""
    conn = get_db()
    try:
        total = conn.execute("SELECT COUNT(*) FROM transactions").fetchone()[0]
        suspicious = conn.execute(
            "SELECT COUNT(*) FROM transactions WHERE is_suspicious = 1"
        ).fetchone()[0]
        flagged_accounts = conn.execute(
            "SELECT COUNT(*) FROM accounts WHERE is_flagged = 1"
        ).fetchone()[0]
        open_alerts = conn.execute(
            "SELECT COUNT(*) FROM alerts WHERE status = 'OPEN'"
        ).fetchone()[0]
        return {
            "total_transactions": total,
            "suspicious_count": suspicious,
            "normal_count": total - suspicious,
            "flagged_accounts": flagged_accounts,
            "open_alerts": open_alerts,
        }
    finally:
        conn.close()


# Initialize database on import
init_db()
