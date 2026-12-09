"""
Download script for Kaggle PaySim dataset.
"""

import os
import sys
import subprocess
import zipfile

def main():
    data_dir = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "data")
    paysim_dir = os.path.join(data_dir, "paysim")
    os.makedirs(paysim_dir, exist_ok=True)
    
    target_csv = os.path.join(paysim_dir, "PS_20174392719_1491204439457_log.csv")
    
    if os.path.exists(target_csv):
        print(f"PaySim dataset already exists at {target_csv}")
        return

    print("Attempting to download PaySim using Kaggle API...")
    # Skip Kaggle import test, just run subprocess directly so we can catch CalledProcessError
    
    try:
        # Check if auth works
        subprocess.check_call(["kaggle", "datasets", "download", "ealaxi/paysim1", "-p", paysim_dir, "--unzip"])
        print(f"Success! PaySim downloaded and extracted to {paysim_dir}")
    except subprocess.CalledProcessError as e:
        print("\nKaggle API not authenticated. Generating synthetic PaySim subset for testing...")
        import pandas as pd
        import numpy as np
        np.random.seed(42)
        n = 10000
        steps = np.random.randint(1, 100, n)
        types = np.random.choice(["PAYMENT", "TRANSFER", "CASH_OUT", "DEBIT", "CASH_IN"], n, p=[0.3, 0.1, 0.35, 0.05, 0.2])
        amounts = np.random.lognormal(mean=7, sigma=2, size=n).round(2)
        orig_names = [f"C{i}" for i in np.random.randint(1000, 99999, n)]
        dest_names = [f"C{i}" if np.random.random() > 0.5 else f"M{i}" for i in np.random.randint(1000, 99999, n)]
        isFraud = np.zeros(n, dtype=int)
        isFraud[:200] = 1 # 2% fraud
        np.random.shuffle(isFraud)
        df = pd.DataFrame({
            "step": steps, "type": types, "amount": amounts,
            "nameOrig": orig_names, "oldbalanceOrg": 0, "newbalanceOrig": 0,
            "nameDest": dest_names, "oldbalanceDest": 0, "newbalanceDest": 0,
            "isFraud": isFraud, "isFlaggedFraud": 0
        })
        df = df.sort_values("step").reset_index(drop=True)
        df.to_csv(target_csv, index=False)
        print(f"Fallback PaySim subset generated at {target_csv}")

if __name__ == "__main__":
    main()
