"""
Synthetic Financial Transaction Dataset Generator
Generates realistic INR-denominated transactions with 5 types of money laundering patterns.

Patterns:
1. Structuring (Smurfing) - Breaking large amounts below reporting threshold
2. Layering - Rapid chain of transfers between multiple accounts 
3. Round-tripping - Money sent through chain and returned to origin
4. Large single transfers - Unusually high-value transactions
5. Rapid-fire transfers - Many transactions in a very short time window
"""

import numpy as np
import pandas as pd
from datetime import datetime, timedelta
import uuid
import os

from ml.config import (
    RANDOM_SEED, DATASET_SIZE, CONTAMINATION_RATE, NUM_ACCOUNTS,
    DATA_DIR, DATASET_FILENAME,
    NORMAL_AMOUNT_MEAN, NORMAL_AMOUNT_STD, NORMAL_AMOUNT_MIN, NORMAL_AMOUNT_MAX,
    STRUCTURING_AMOUNT_MIN, STRUCTURING_AMOUNT_MAX, STRUCTURING_NUM_TXS,
    LAYERING_CHAIN_LENGTH, LAYERING_AMOUNT_RANGE, LAYERING_TIME_GAP_SECONDS,
    ROUNDTRIP_AMOUNT_RANGE,
    LARGE_TRANSFER_AMOUNT_RANGE,
    RAPIDFIRE_NUM_TXS, RAPIDFIRE_TIME_WINDOW_SECONDS, RAPIDFIRE_AMOUNT_RANGE,
    ROUND_AMOUNTS,
)


def generate_account_ids(n_accounts, seed=RANDOM_SEED):
    """Generate unique account IDs."""
    rng = np.random.RandomState(seed)
    return [f"ACC_{i:04d}" for i in range(n_accounts)]


def generate_normal_transactions(n_transactions, accounts, start_time, rng):
    """Generate normal (legitimate) financial transactions."""
    transactions = []
    
    print("    Vectorizing senders and receivers...")
    senders = rng.choice(accounts, size=n_transactions)
    receivers = rng.choice(accounts, size=n_transactions)
    self_transfers = senders == receivers
    while self_transfers.sum() > 0:
        receivers[self_transfers] = rng.choice(accounts, size=self_transfers.sum())
        self_transfers = senders == receivers
        
    print("    Vectorizing amounts and types...")
    amounts = np.clip(
        rng.normal(NORMAL_AMOUNT_MEAN, NORMAL_AMOUNT_STD, size=n_transactions),
        NORMAL_AMOUNT_MIN,
        NORMAL_AMOUNT_MAX
    )
    
    time_offsets = rng.randint(0, 30 * 24 * 3600, size=n_transactions)
    tx_type_choices = ["TRANSFER", "PAYMENT", "DEPOSIT", "WITHDRAWAL"]
    tx_types = rng.choice(tx_type_choices, p=[0.4, 0.3, 0.15, 0.15], size=n_transactions)
    
    print("    Compiling transactions list...")
    for i in range(n_transactions):
        if i % 50000 == 0:
            print(f"      Appended {i}/{n_transactions}")
        transactions.append({
            "tx_id": str(uuid.uuid4())[:12],
            "timestamp": start_time + timedelta(seconds=int(time_offsets[i])),
            "sender_id": senders[i],
            "receiver_id": receivers[i],
            "amount": round(float(amounts[i]), 2),
            "tx_type": tx_types[i],
            "is_laundering": 0,
            "laundering_type": "none",
        })
    print("    Done compiling list.")
    return transactions


def generate_structuring_pattern(accounts, start_time, rng):
    """
    Pattern 1: Structuring (Smurfing)
    Break a large amount into multiple smaller transactions just below the reporting threshold.
    """
    transactions = []
    sender = rng.choice(accounts)
    num_txs = rng.randint(*STRUCTURING_NUM_TXS)
    
    # Generate timestamps close together (within a few hours)
    base_time = start_time + timedelta(seconds=rng.randint(0, 25 * 24 * 3600))
    
    for i in range(num_txs):
        receiver = rng.choice([a for a in accounts if a != sender])
        amount = round(rng.uniform(STRUCTURING_AMOUNT_MIN, STRUCTURING_AMOUNT_MAX), 2)
        timestamp = base_time + timedelta(minutes=rng.randint(5, 120) * (i + 1))
        
        transactions.append({
            "tx_id": str(uuid.uuid4())[:12],
            "timestamp": timestamp,
            "sender_id": sender,
            "receiver_id": receiver,
            "amount": amount,
            "tx_type": "TRANSFER",
            "is_laundering": 1,
            "laundering_type": "structuring",
        })
    
    return transactions


def generate_layering_pattern(accounts, start_time, rng):
    """
    Pattern 2: Layering
    Rapid chain of transfers through multiple intermediary accounts.
    """
    transactions = []
    chain_length = rng.randint(*LAYERING_CHAIN_LENGTH)
    amount = round(rng.uniform(*LAYERING_AMOUNT_RANGE), 2)
    
    # Select chain of accounts
    chain_accounts = list(rng.choice(accounts, size=chain_length + 1, replace=False))
    
    base_time = start_time + timedelta(seconds=rng.randint(0, 25 * 24 * 3600))
    
    for i in range(chain_length):
        time_gap = rng.randint(*LAYERING_TIME_GAP_SECONDS)
        timestamp = base_time + timedelta(seconds=time_gap * (i + 1))
        
        # Slightly vary amount to avoid detection (±2%)
        varied_amount = round(amount * rng.uniform(0.98, 1.02), 2)
        
        transactions.append({
            "tx_id": str(uuid.uuid4())[:12],
            "timestamp": timestamp,
            "sender_id": chain_accounts[i],
            "receiver_id": chain_accounts[i + 1],
            "amount": varied_amount,
            "tx_type": "TRANSFER",
            "is_laundering": 1,
            "laundering_type": "layering",
        })
    
    return transactions


def generate_roundtrip_pattern(accounts, start_time, rng):
    """
    Pattern 3: Round-tripping
    Money sent through a chain of accounts and eventually returns to the sender.
    """
    transactions = []
    chain_length = rng.randint(3, 6)
    amount = round(rng.uniform(*ROUNDTRIP_AMOUNT_RANGE), 2)
    
    chain_accounts = list(rng.choice(accounts, size=chain_length, replace=False))
    # Add original sender at the end to complete the round trip
    chain_accounts.append(chain_accounts[0])
    
    base_time = start_time + timedelta(seconds=rng.randint(0, 25 * 24 * 3600))
    
    for i in range(len(chain_accounts) - 1):
        time_gap = rng.randint(600, 7200)  # 10 min to 2 hours
        timestamp = base_time + timedelta(seconds=time_gap * (i + 1))
        
        varied_amount = round(amount * rng.uniform(0.95, 1.05), 2)
        
        transactions.append({
            "tx_id": str(uuid.uuid4())[:12],
            "timestamp": timestamp,
            "sender_id": chain_accounts[i],
            "receiver_id": chain_accounts[i + 1],
            "amount": varied_amount,
            "tx_type": "TRANSFER",
            "is_laundering": 1,
            "laundering_type": "round_tripping",
        })
    
    return transactions


def generate_large_transfer_pattern(accounts, start_time, rng):
    """
    Pattern 4: Large single transfers
    Unusually high-value single transactions.
    """
    sender = rng.choice(accounts)
    receiver = rng.choice([a for a in accounts if a != sender])
    amount = round(rng.uniform(*LARGE_TRANSFER_AMOUNT_RANGE), 2)
    
    timestamp = start_time + timedelta(seconds=rng.randint(0, 30 * 24 * 3600))
    
    # Use round amounts sometimes to simulate common laundering behavior
    if rng.random() < 0.4:
        amount = float(rng.choice(ROUND_AMOUNTS)) * rng.randint(1, 5)
    
    return [{
        "tx_id": str(uuid.uuid4())[:12],
        "timestamp": timestamp,
        "sender_id": sender,
        "receiver_id": receiver,
        "amount": amount,
        "tx_type": "TRANSFER",
        "is_laundering": 1,
        "laundering_type": "large_transfer",
    }]


def generate_rapidfire_pattern(accounts, start_time, rng):
    """
    Pattern 5: Rapid-fire transfers
    Many transactions from the same sender within a very short time window.
    """
    transactions = []
    sender = rng.choice(accounts)
    num_txs = rng.randint(*RAPIDFIRE_NUM_TXS)
    
    base_time = start_time + timedelta(seconds=rng.randint(0, 25 * 24 * 3600))
    
    for i in range(num_txs):
        receiver = rng.choice([a for a in accounts if a != sender])
        amount = round(rng.uniform(*RAPIDFIRE_AMOUNT_RANGE), 2)
        
        # All within the rapid-fire window
        time_offset = rng.randint(0, RAPIDFIRE_TIME_WINDOW_SECONDS)
        timestamp = base_time + timedelta(seconds=time_offset)
        
        transactions.append({
            "tx_id": str(uuid.uuid4())[:12],
            "timestamp": timestamp,
            "sender_id": sender,
            "receiver_id": receiver,
            "amount": amount,
            "tx_type": "TRANSFER",
            "is_laundering": 1,
            "laundering_type": "rapid_fire",
        })
    
    return transactions


def generate_dataset(n_transactions=DATASET_SIZE, contamination=CONTAMINATION_RATE, 
                     seed=RANDOM_SEED, save=True):
    """
    Generate the full synthetic transaction dataset.
    
    Args:
        n_transactions: Total number of transactions
        contamination: Fraction of fraudulent transactions (0-1)
        seed: Random seed for reproducibility
        save: Whether to save to CSV
        
    Returns:
        pd.DataFrame with all transactions
    """
    rng = np.random.RandomState(seed)
    accounts = generate_account_ids(NUM_ACCOUNTS, seed)
    start_time = datetime(2024, 1, 1)
    
    n_fraud = int(n_transactions * contamination)
    n_normal = n_transactions - n_fraud
    
    print(f"Generating synthetic AML dataset...")
    print(f"  Total transactions: {n_transactions:,}")
    print(f"  Normal: {n_normal:,} | Fraudulent: {n_fraud:,} ({contamination*100:.1f}%)")
    
    print("  Starting normal generator...")
    # Generate normal transactions
    all_transactions = generate_normal_transactions(n_normal, accounts, start_time, rng)
    print("  Normal done. Starting fraud generator...")

    # Generate fraudulent transactions — distribute across 5 pattern types
    pattern_generators = [
        generate_structuring_pattern,
        generate_layering_pattern,
        generate_roundtrip_pattern,
        generate_large_transfer_pattern,
        generate_rapidfire_pattern,
    ]
    
    fraud_transactions = []
    fraud_count = 0
    pattern_idx = 0
    
    print_idx = 0
    while fraud_count < n_fraud:
        if print_idx % 1000 == 0:
            print(f"    Fraud count: {fraud_count}/{n_fraud}")
        generator = pattern_generators[pattern_idx % len(pattern_generators)]
        pattern_txs = generator(accounts, start_time, rng)
        
        # Don't exceed the target fraud count
        remaining = n_fraud - fraud_count
        pattern_txs = pattern_txs[:remaining]
        
        fraud_transactions.extend(pattern_txs)
        fraud_count += len(pattern_txs)
        pattern_idx += 1
        print_idx += 1
    
    print("  Fraud done. Extending & Compiling DataFrame...")
    all_transactions.extend(fraud_transactions)
    
    # Create DataFrame
    df = pd.DataFrame(all_transactions)
    df = df.sort_values("timestamp").reset_index(drop=True)
    
    # Print summary per pattern type
    fraud_df = df[df["is_laundering"] == 1]
    print(f"\n  Laundering pattern distribution:")
    for ptype in fraud_df["laundering_type"].unique():
        count = len(fraud_df[fraud_df["laundering_type"] == ptype])
        print(f"    {ptype}: {count} transactions")
    
    if save:
        filepath = os.path.join(DATA_DIR, DATASET_FILENAME)
        df.to_csv(filepath, index=False)
        print(f"\n  Dataset saved to: {filepath}")
    
    return df


if __name__ == "__main__":
    df = generate_dataset()
    print(f"\nDataset shape: {df.shape}")
    print(f"Columns: {list(df.columns)}")
    print(f"\nClass distribution:")
    print(df["is_laundering"].value_counts())
