"""
senseurcity_data.py - loader for the SensEURCity low-cost air-quality dataset (Zagreb).

85 AirSensEUR sensor boxes in Antwerp, Oslo and Zagreb, 2020-2021, with co-located
reference-station data (Van Poppel et al., 2023, Scientific Data; Zenodo record 7669644, v3.0.0).
We use Zagreb: every box stood next to the same reference station twice,
spring/summer 2020 ("first co-location") and spring 2021 ("second co-location").

Usage (from a notebook in the notebooks/ folder):
    import sys; sys.path.append("..")
    from src.senseurcity_data import load_zagreb, colocation_periods
"""
from pathlib import Path

import pandas as pd

DATA_DIR = Path(__file__).resolve().parent.parent / "data" / "senseurcity" / "senseurcity_data_v03"
CACHE = Path(__file__).resolve().parent.parent / "data" / "senseurcity" / "zagreb_hourly.pkl"

# Columns we need from each sensor file
SIGNALS = ["OX_A431_P1", "NO2_B43F_P1", "SHT31TE", "SHT31HE"]   # ozone+NO2 sensor, NO2 sensor, temperature, humidity
REFERENCE = ["Ref.O3", "Ref.NO2"]                              # reference-station values (the "truth")


def load_metadata(data_dir=DATA_DIR):
    meta = pd.read_csv(Path(data_dir) / "metadata" / "metadata_dates_fixed.csv", encoding="latin1", dtype=str)
    for c in meta.columns:
        if c.endswith(("Start", "End")):
            meta[c] = pd.to_datetime(meta[c], errors="coerce", utc=True)
    return meta


def load_zagreb(data_dir=DATA_DIR, cache=CACHE):
    """Hourly averages for every Zagreb sensor box: {box_id: DataFrame}.

    The raw files are 1-minute data (~250 MB each). The first run reads them all (a few minutes)
    and saves a small hourly cache; later runs load the cache in seconds."""
    if Path(cache).exists():
        return pd.read_pickle(cache)
    boxes = {}
    for f in sorted((Path(data_dir) / "dataset").glob("Zagreb_*.csv")):
        box = f.stem.split("_")[1]
        d = pd.read_csv(f, usecols=lambda c: c in ["date"] + SIGNALS + REFERENCE, low_memory=False)
        d["date"] = pd.to_datetime(d["date"], utc=True, errors="coerce")
        d = d.dropna(subset=["date"]).set_index("date")
        boxes[box] = d.apply(pd.to_numeric, errors="coerce").resample("1h").mean()
        print(f"  read {f.name}")
    pd.to_pickle(boxes, cache)
    return boxes


def colocation_periods(meta, boxes, min_days=30):
    """Boxes with at least `min_days` in BOTH co-locations, plus the time span that all of
    them share in each co-location (one day trimmed at each end, when boxes were being moved)."""
    z = meta[meta["City"] == "Zagreb"].set_index("ASEs")
    ok = []
    for b in boxes:
        if b not in z.index:
            continue
        m = z.loc[b]
        d1 = (m["First_Col_End"] - m["First_Col_Start"]) / pd.Timedelta("1D")
        d2 = (m["Second_Col_End"] - m["Second_Col_Start"]) / pd.Timedelta("1D")
        if d1 >= min_days and d2 >= min_days:
            ok.append(b)
    day = pd.Timedelta("1D")
    while True:
        zz = z.loc[ok]
        first = (zz["First_Col_Start"].max().ceil("D") + day, zz["First_Col_End"].min().floor("D") - day)
        second = (zz["Second_Col_Start"].max().ceil("D") + day, zz["Second_Col_End"].min().floor("D") - day)
        # also check the DATA: a box must have complete readings for at least half of both periods
        cols = SIGNALS + ["Ref.O3"]
        good = [b for b in ok
                if boxes[b].loc[first[0]:first[1], cols].dropna().shape[0] >= 0.5 * (first[1] - first[0]) / pd.Timedelta("1h")
                and boxes[b].loc[second[0]:second[1], cols].dropna().shape[0] >= 0.5 * (second[1] - second[0]) / pd.Timedelta("1h")]
        if good == ok:
            return ok, first, second
        ok = good
