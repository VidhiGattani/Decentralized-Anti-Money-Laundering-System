"""
Adapter to load and process the Kaggle PaySim dataset into the format 
our AML Hybrid framework expects.
"""

import pandas as pd
import numpy as np
from datetime import datetime, timedelta

def load_paysim_data(filepath):
    """
    Load PaySim CSV and convert to the project's standard transaction schema.
    
    PaySim Schema:
    step, type, amount, nameOrig, oldbalanceOrg, newbalanceOrig, 
    nameDest, oldbalanceDest, newbalanceDest, isFraud, isFlaggedFraud
    """
    print(f"Loading PaySim dataset from {filepath}...")
    
    try:
        # Load the whole row including balances for pattern detection
        usecols = ['step', 'type', 'amount', 'nameOrig', 'oldbalanceOrg', 'newbalanceOrig',
                   'nameDest', 'oldbalanceDest', 'newbalanceDest', 'isFraud']
        df_raw = pd.read_csv(filepath, usecols=usecols)
        
        # Subsample to avoid hanging OneClassSVM on 6M rows, keeping fraud ratio intact
        if len(df_raw) > 100000:
            df_fraud = df_raw[df_raw['isFraud'] == 1]
            df_normal = df_raw[df_raw['isFraud'] == 0].sample(100000 - len(df_fraud), random_state=42)
            df_raw = pd.concat([df_fraud, df_normal]).sample(frac=1, random_state=42).reset_index(drop=True)
            
        print(f"Loaded {len(df_raw):,} raw PaySim transactions.")
        
        # We need to map `step` (1 step = 1 hour) into chronological timestamps
        # Assuming an arbitrary start date, e.g., 2024-01-01 00:00:00
        base_time = datetime(2024, 1, 1)
        
        print("Converting steps to timestamps...")
        # Vectorized time conversion
        # step 1 => base_time + 1 hr
        time_deltas = pd.to_timedelta(df_raw['step'], unit='h')
        df_raw['timestamp'] = (base_time + time_deltas).dt.strftime('%Y-%m-%dT%H:%M:%S')

        # Map to expected standard schema
        df = pd.DataFrame({
            'source_system': 'paysim',
            'transaction_id': [f"TXP_{i}" for i in range(len(df_raw))],
            'sender_id': df_raw['nameOrig'],
            'receiver_id': df_raw['nameDest'],
            'amount': df_raw['amount'],
            'currency': 'USD',  # PaySim doesn't specify, assume default standard
            'timestamp': df_raw['timestamp'],
            'laundering_type': np.where(df_raw['isFraud'] == 1, 'illicit_transfer', 'none'),
            'is_laundering': df_raw['isFraud'],
            'oldbalanceOrg': df_raw['oldbalanceOrg'],
            'newbalanceOrig': df_raw['newbalanceOrig'],
            'oldbalanceDest': df_raw['oldbalanceDest'],
            'newbalanceDest': df_raw['newbalanceDest']
        })

        return df

    except FileNotFoundError:
        raise FileNotFoundError(
            f"\nPaySim dataset not found at {filepath}.\n"
            "Please download PS_20174392719_1491204439457_log.csv from Kaggle "
            "and place it in the data/paysim/ folder."
        )
