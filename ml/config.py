"""
Centralized Configuration for AML Detection System
All hyperparameters, thresholds, and paths are defined here for reproducibility.
Supports multiple currencies: INR, USD, ETH, BTC
"""

import os

# ─── Paths ───────────────────────────────────────────────────────────────────
BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA_DIR = os.path.join(BASE_DIR, "data")
RESULTS_DIR = os.path.join(BASE_DIR, "results")
FIGURES_DIR = os.path.join(RESULTS_DIR, "figures")
TABLES_DIR = os.path.join(RESULTS_DIR, "tables")
METRICS_DIR = os.path.join(RESULTS_DIR, "metrics")
MODELS_DIR = os.path.join(BASE_DIR, "ml", "models")
DB_PATH = os.path.join(DATA_DIR, "aml_shield.db")

# Create directories if they don't exist
for d in [DATA_DIR, RESULTS_DIR, FIGURES_DIR, TABLES_DIR, METRICS_DIR, MODELS_DIR]:
    os.makedirs(d, exist_ok=True)

# ─── Dataset Generation ─────────────────────────────────────────────────────
RANDOM_SEED = 42
DATASET_SIZE = 200_000
CONTAMINATION_RATE = 0.10  # 10% fraudulent transactions (yielding 20,000 samples)
NUM_ACCOUNTS = 2_000      # Number of unique accounts
DATASET_FILENAME = "synthetic_transactions.csv"

# ─── Multi-Currency Configuration ────────────────────────────────────────────
SUPPORTED_CURRENCIES = ["INR", "USD", "ETH", "BTC"]
DEFAULT_CURRENCY = "INR"

CURRENCY_CONFIG = {
    "INR": {
        "symbol": "₹",
        "name": "Indian Rupee",
        "reporting_threshold": 5_00_000,       # ₹5,00,000 (PMLA)
        "structuring_threshold": 4_90_000,     # Just below reporting
        "round_amounts": [1_00_000, 2_00_000, 3_00_000, 5_00_000, 10_00_000],
        "normal_mean": 25_000,
        "normal_std": 15_000,
        "normal_min": 100,
        "normal_max": 5_00_000,
    },
    "USD": {
        "symbol": "$",
        "name": "US Dollar",
        "reporting_threshold": 10_000,          # $10,000 (BSA/FinCEN)
        "structuring_threshold": 9_500,
        "round_amounts": [1_000, 5_000, 10_000, 25_000, 50_000],
        "normal_mean": 500,
        "normal_std": 300,
        "normal_min": 1,
        "normal_max": 10_000,
    },
    "ETH": {
        "symbol": "ETH",
        "name": "Ethereum",
        "reporting_threshold": 10.0,            # 10 ETH (~$25,000)
        "structuring_threshold": 9.5,
        "round_amounts": [0.5, 1.0, 2.0, 5.0, 10.0, 50.0],
        "normal_mean": 0.5,
        "normal_std": 0.3,
        "normal_min": 0.001,
        "normal_max": 10.0,
    },
    "BTC": {
        "symbol": "BTC",
        "name": "Bitcoin",
        "reporting_threshold": 0.5,             # 0.5 BTC (~$25,000)
        "structuring_threshold": 0.48,
        "round_amounts": [0.01, 0.05, 0.1, 0.5, 1.0, 5.0],
        "normal_mean": 0.02,
        "normal_std": 0.015,
        "normal_min": 0.0001,
        "normal_max": 0.5,
    },
}

# Backwards-compatible aliases for INR
CURRENCY = "INR"
CURRENCY_SYMBOL = CURRENCY_CONFIG["INR"]["symbol"]
NORMAL_AMOUNT_MEAN = CURRENCY_CONFIG["INR"]["normal_mean"]
NORMAL_AMOUNT_STD = CURRENCY_CONFIG["INR"]["normal_std"]
NORMAL_AMOUNT_MIN = CURRENCY_CONFIG["INR"]["normal_min"]
NORMAL_AMOUNT_MAX = CURRENCY_CONFIG["INR"]["normal_max"]
HIGH_AMOUNT_THRESHOLD = CURRENCY_CONFIG["INR"]["reporting_threshold"]
STRUCTURING_THRESHOLD = CURRENCY_CONFIG["INR"]["structuring_threshold"]
ROUND_AMOUNTS = CURRENCY_CONFIG["INR"]["round_amounts"]

# ─── Laundering Pattern Parameters ──────────────────────────────────────────
# Pattern 1: Structuring (Smurfing) -- break ₹10L into many ₹4.9L transactions
STRUCTURING_AMOUNT_MIN = 3_00_000
STRUCTURING_AMOUNT_MAX = 4_90_000
STRUCTURING_NUM_TXS = (3, 8)      # Number of split transactions

# Pattern 2: Layering -- rapid chain transfers
LAYERING_CHAIN_LENGTH = (3, 7)     # Chain length range
LAYERING_AMOUNT_RANGE = (2_00_000, 15_00_000)
LAYERING_TIME_GAP_SECONDS = (30, 300)  # 30s to 5min between transfers

# Pattern 3: Round-tripping -- money goes out and comes back
ROUNDTRIP_AMOUNT_RANGE = (5_00_000, 25_00_000)

# Pattern 4: Large single transfers
LARGE_TRANSFER_AMOUNT_RANGE = (10_00_000, 50_00_000)

# Pattern 5: Rapid-fire transfers
RAPIDFIRE_NUM_TXS = (10, 25)
RAPIDFIRE_TIME_WINDOW_SECONDS = 3600  # All within 1 hour
RAPIDFIRE_AMOUNT_RANGE = (10_000, 2_00_000)

# ─── Isolation Forest Hyperparameters ────────────────────────────────────────
IF_N_ESTIMATORS = 200
IF_CONTAMINATION = 0.05
IF_MAX_SAMPLES = "auto"
IF_RANDOM_STATE = RANDOM_SEED

# ─── One-Class SVM Hyperparameters ───────────────────────────────────────────
SVM_KERNEL = "rbf"
SVM_NU = 0.05
SVM_GAMMA = "scale"

# ─── Enhanced Rule-Based Scoring ─────────────────────────────────────────────
RULE_WEIGHTS = {
    "structuring": 0.10,
    "rapid_movement": 0.10,
    "account_drained": 0.25,
    "dormant_spike": 0.05,
    "circular_trading": 0.05,
    "high_amount": 0.10,
    "round_amount": 0.05,
    "high_deviation": 0.10,
    "rapid_frequency": 0.10,
    "many_recipients": 0.05,
    "just_below_threshold": 0.05,
}

RAPID_FREQUENCY_THRESHOLD = 5      # >5 transactions in 1 hour
DEVIATION_SIGMA_THRESHOLD = 3.0    # >3sigma from mean
MANY_RECIPIENTS_THRESHOLD = 10     # >10 unique recipients in 24h
STRUCTURING_WINDOW_HOURS = 24      # Aggregate volume window
DORMANT_DAYS_THRESHOLD = 30        # Days of inactivity before "dormant"
LAYERING_RATIO_MIN = 0.80          # Income/outflow ratio for pass-through
LAYERING_RATIO_MAX = 1.20
LAYERING_WINDOW_DAYS = 14

# ─── Hybrid Scoring ─────────────────────────────────────────────────────────
ALPHA = 0.5           # Weight for ML anomaly score
BETA = 0.5            # Weight for rule-based score
SUSPICIOUS_THRESHOLD = 0.5  # Threshold for flagging as suspicious

# ─── Ablation Study ─────────────────────────────────────────────────────────
ABLATION_ALPHA_RANGE = [round(x * 0.1, 1) for x in range(11)]  # 0.0 to 1.0

# ─── Visualization ──────────────────────────────────────────────────────────
FIGURE_DPI = 300
FIGURE_FORMAT = "png"
COLOR_NORMAL = "#00d4ff"
COLOR_SUSPICIOUS = "#ff4757"
COLOR_HYBRID = "#7bed9f"
COLOR_IF = "#ffa502"
COLOR_RULE = "#5352ed"
COLOR_SVM = "#ff6b81"
