"""
intel_data.py - loader for the Intel Berkeley Research Lab sensor network data.

54 wireless sensors (motes) in one lab, Feb 28 - Apr 5 2004, reading
temperature (deg C), humidity (%), light (lux) and battery voltage (V)
about every 31 seconds. Official source: db.csail.mit.edu/labdata (Bodik et al., 2004).

Usage (from a notebook in the notebooks/ folder):
    import sys; sys.path.append("..")
    from src.intel_data import load_intel, to_wide, load_locations, nearest_neighbours
"""
from pathlib import Path

import numpy as np
import pandas as pd

DATA_DIR = Path(__file__).resolve().parent.parent / "data" / "intel"
COLUMNS = ["date", "time", "epoch", "mote", "temperature", "humidity", "light", "voltage"]


def load_intel(data_dir=DATA_DIR):
    """Read all ~2.3 million readings into one table (reads the compressed file directly)."""
    data_dir = Path(data_dir)
    path = next(p for p in [data_dir / "data.txt.xz", data_dir / "data.txt.gz", data_dir / "data.txt"] if p.exists())
    df = pd.read_csv(path, sep=r"\s+", header=None, names=COLUMNS)
    df = df.dropna(subset=["mote", "temperature"])
    df = df[(df["mote"] >= 1) & (df["mote"] <= 54)].copy()
    df["mote"] = df["mote"].astype(int)
    df["timestamp"] = pd.to_datetime(df["date"] + " " + df["time"], format="mixed", errors="coerce")
    return df.dropna(subset=["timestamp"]).drop(columns=["date", "time", "epoch"])


def to_wide(df, value, freq="5min", valid=None):
    """One column per mote, one row per time step (average over `freq`).

    valid : optional (low, high) range; readings outside it are treated as missing.
    Short gaps (up to 30 minutes) are filled by straight-line interpolation."""
    d = df[["timestamp", "mote", value]].copy()
    if valid is not None:
        d = d[d[value].between(*valid)]
    wide = d.set_index("timestamp").groupby("mote")[value].resample(freq).mean().unstack(0)
    steps = int(pd.Timedelta("30min") / pd.Timedelta(freq))
    return wide.interpolate(limit=steps, limit_area="inside")


def load_locations(data_dir=DATA_DIR):
    """x, y position (metres) of every mote."""
    return pd.read_csv(Path(data_dir) / "mote_locs.txt", sep=r"\s+", header=None,
                       names=["mote", "x", "y"]).set_index("mote")


def nearest_neighbours(target, candidates, locations, k=5):
    """The k motes closest to `target` (straight-line distance), from `candidates`."""
    xy = locations.loc[list(candidates), ["x", "y"]]
    dist = np.sqrt(((xy - locations.loc[target, ["x", "y"]]) ** 2).sum(axis=1))
    return list(dist.drop(target, errors="ignore").sort_values().index[:k])


def neighbour_residuals(values):
    """For each column (mote): its value minus the median of all columns at that time.

    If the whole room warms up, every mote rises together and the residuals do not change.
    If ONE mote drifts, its residual moves away from zero."""
    values = np.asarray(values, dtype=float)
    return values - np.median(values, axis=1, keepdims=True)
