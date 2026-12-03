"""
gas_data.py - reusable loader for the UCI Gas Sensor Array Drift dataset.

Every notebook that needs the gas data imports from here, so the loading
code is written once and is identical everywhere.

Usage (from a notebook in the notebooks/ folder):
    import sys; sys.path.append("..")
    from src.gas_data import load_gas_data, FEATURE_NAMES, GAS_NAMES, BATCH_MONTHS
    df = load_gas_data()
"""
from pathlib import Path

import pandas as pd
from sklearn.datasets import load_svmlight_file

# The 6 gases, by label number (dataset documentation)
GAS_NAMES = {1: "Ethanol", 2: "Ethylene", 3: "Ammonia",
             4: "Acetaldehyde", 5: "Acetone", 6: "Toluene"}

# When each batch was recorded, in months since the start (Vergara et al., 2012)
BATCH_MONTHS = {1: "1-2", 2: "3-10", 3: "11-13", 4: "14-15", 5: "16",
                6: "17-20", 7: "21", 8: "22-23", 9: "24-30", 10: "36"}

# 16 sensors x 8 features = 128 columns: s01_f1 ... s16_f8
FEATURE_NAMES = [f"s{sensor:02d}_f{feat}" for sensor in range(1, 17) for feat in range(1, 9)]

DEFAULT_DIR = Path(__file__).resolve().parent.parent / "data" / "gas" / "Dataset"


def load_gas_data(data_dir=DEFAULT_DIR):
    """Load all 10 batches into one DataFrame, in time order.

    Columns: the 128 features, 'gas_id' (1-6), 'gas' (name), 'batch' (1-10).
    """
    data_dir = Path(data_dir)
    tables = []
    for b in range(1, 11):
        X, y = load_svmlight_file(str(data_dir / f"batch{b}.dat"), n_features=128)
        part = pd.DataFrame(X.toarray(), columns=FEATURE_NAMES)
        part["gas_id"] = y.astype(int)
        part["batch"] = b
        tables.append(part)
    df = pd.concat(tables, ignore_index=True)
    df["gas"] = df["gas_id"].map(GAS_NAMES)
    return df


def get_batch(df, batch):
    """Return (X, y) for one batch: X = 128 features as a NumPy array, y = gas_id labels."""
    part = df[df["batch"] == batch]
    return part[FEATURE_NAMES].to_numpy(), part["gas_id"].to_numpy()
