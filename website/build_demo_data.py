"""
build_demo_data.py - export the numbers the website needs into website/demo_data.js

Run from the website folder:   python build_demo_data.py
It replays the gas sensor stream (same setup as notebook 07, seed 42) with each
retraining strategy and records, window by window: accuracy, detector score, alarms,
retrains and labels used. It also collects the result tables of notebooks 04-07.
"""
import sys, json
sys.path.append("..")
import numpy as np
import pandas as pd
from pathlib import Path
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA
from sklearn.linear_model import LogisticRegression

from src.gas_data import load_gas_data, FEATURE_NAMES, GAS_NAMES, BATCH_MONTHS
from src.detectors import KSDetector, PCAReconstructionDetector

RESULTS = Path("../results")
WINDOW, N_LABELS, SEED = 100, 200, 42

def make_model():
    return make_pipeline(StandardScaler(), LogisticRegression(C=100, max_iter=3000))

def make_ks(Xn):
    d = KSDetector(n_components=10).fit(Xn); d.calibrate(alpha=0.05); return d

def make_pca(Xn):
    d = PCAReconstructionDetector().fit(Xn); d.calibrate(Xn, window_size=WINDOW, n_windows=300); return d

df_all = load_gas_data()
df = df_all.sample(frac=1, random_state=SEED).sort_values("batch", kind="stable").reset_index(drop=True)
b1 = df[df["batch"] == 1]
ref = b1.sample(frac=0.5, random_state=SEED)
stream = pd.concat([b1.drop(ref.index), df[df["batch"] > 1]]).reset_index(drop=True)
X_ref, y_ref = ref[FEATURE_NAMES].to_numpy(), ref["gas_id"].to_numpy()
X, y, batch = stream[FEATURE_NAMES].to_numpy(), stream["gas_id"].to_numpy(), stream["batch"].to_numpy()


def replay(strategy, make_detector=make_ks, every=1000):
    """Same logic as src/retraining.simulate, but logs every window."""
    model = make_model().fit(X_ref, y_ref)
    det = make_detector(X_ref)
    labels, pending, last = len(y_ref), None, False
    rows = []
    for start in range(0, len(y), WINDOW):
        end = min(start + WINDOW, len(y))
        acc = float((model.predict(X[start:end]) == y[start:end]).mean())
        score = float(det.score(X[start:end]))
        alarm = bool(score > det.threshold if det.higher_is_drift else score < det.threshold)
        # "drift level": 1.0 = exactly at the alarm threshold, capped at 3
        if det.higher_is_drift:
            level = score / det.threshold
        else:
            level = np.log10(max(score, 1e-300)) / np.log10(det.threshold)
        level = round(float(min(3.0, max(0.0, level))), 3)
        event = None
        if pending is not None and end >= pending:
            lo = pending - N_LABELS
            model = make_model().fit(X[lo:pending], y[lo:pending])
            labels += N_LABELS
            det = make_detector(X[lo:pending])
            pending, last, event = None, False, "retrain"
        if pending is None:
            if strategy == "detector":
                if alarm and last:
                    pending, event = end + N_LABELS, "alarm"
                last = alarm
            elif strategy == "schedule" and end % every == 0:
                pending, event = end + N_LABELS, "request"
            elif strategy == "always":
                pending, event = end + N_LABELS, "request"
        rows.append(dict(acc=round(acc, 3), level=level, alarm=alarm, event=event, labels=labels))
    return rows, det.higher_is_drift


strategies = {
    "frozen": ("Frozen", dict(strategy="frozen")),
    "schedule": ("Schedule (every 1,000)", dict(strategy="schedule")),
    "ks": ("Detector: KS test", dict(strategy="detector", make_detector=make_ks)),
    "pca": ("Detector: PCA", dict(strategy="detector", make_detector=make_pca)),
    "always": ("Always retrain", dict(strategy="always")),
}
replays = {}
for key, (name, kw) in strategies.items():
    rows, higher = replay(**kw)
    # turn the raw score into a 0..1 "drift meter" (1 = at the alarm threshold)
    replays[key] = dict(name=name, acc=[r["acc"] for r in rows], alarm=[r["alarm"] for r in rows], level=[r["level"] for r in rows],
                        event=[r["event"] for r in rows], labels=[r["labels"] for r in rows])
    print(key, "accuracy", round(np.mean([r["acc"] for r in rows]) * 100, 1), "labels", rows[-1]["labels"])

# drift meter: KS score against the ORIGINAL reference (what a frozen system would see)
ks0 = make_ks(X_ref)
meter = []
for start in range(0, len(y), WINDOW):
    p = ks0.score(X[start:start + WINDOW])
    meter.append(round(float(min(1.0, -np.log10(max(p, 1e-30)) / 30)), 3))   # 0 = normal, 1 = extreme

# 2-D picture of the sensor readings (PCA fitted on the reference data)
sc = StandardScaler().fit(X_ref)
pca2 = PCA(2).fit(sc.transform(X_ref))
rng = np.random.default_rng(0)
ref_pts = pca2.transform(sc.transform(X_ref[rng.choice(len(X_ref), min(200, len(X_ref)), replace=False)]))
win_pts = []
for start in range(0, len(y), WINDOW):
    idx = np.arange(start, min(start + WINDOW, len(y)))
    pick = rng.choice(idx, min(25, len(idx)), replace=False)
    P = pca2.transform(sc.transform(X[pick]))
    win_pts.append([[round(a, 2), round(b, 2), int(g)] for (a, b), g in zip(P, y[pick])])
all_pts = np.array([p[:2] for w in win_pts for p in w] + ref_pts.tolist())
lo, hi = np.percentile(all_pts, 1, axis=0), np.percentile(all_pts, 99, axis=0)

wb = [int(batch[s]) for s in range(0, len(y), WINDOW)]

def csv(name, **kw):
    return pd.read_csv(RESULTS / name, **kw)

def records(d):
    return json.loads(d.to_json(orient="records"))

data = dict(
    window=WINDOW, n_labels=N_LABELS, n_readings=int(len(y)),
    gases=[GAS_NAMES[i] for i in sorted(GAS_NAMES)], batch_months={int(k): v for k, v in BATCH_MONTHS.items()},
    batch=wb, meter=meter, replays=replays,
    scatter=dict(ref=[[round(a, 2), round(b, 2)] for a, b in ref_pts], windows=win_pts,
                 xlim=[float(lo[0]), float(hi[0])], ylim=[float(lo[1]), float(hi[1])]),
    frozen=records(csv("02_frozen_model_results.csv")),
    frozen_vs_retrained=records(csv("02_frozen_vs_retrained.csv")),
    rates={"gas": records(csv("04_detection_rate.csv")), "intel": records(csv("05_detection_rate.csv")),
           "city": records(csv("06_detection_rate.csv"))},
    scoreboards={"gas": records(csv("04_scoreboard.csv")), "intel": records(csv("05_scoreboard.csv")),
                 "city": records(csv("06_scoreboard.csv"))},
    false_alarm_fix=records(csv("05_false_alarm_fix.csv", index_col=0).reset_index()),
    # only the 15 clusters with a real battery failure (see report/make_extra_figures.py)
    real_failures=records(pd.read_csv("../report/figures/intel_failures_checked.csv")
                          .query("`real failure`").drop(columns=["excess over network (degC)", "real failure"])),
    city_calibration=records(csv("06_real_calibration_drift.csv")),
    city_alarms=records(csv("06_real_drift_alarms.csv")),
    strategy_summary=records(csv("07_strategy_summary.csv")),
)
Path("demo_data.js").write_text("window.DEMO = " + json.dumps(data, separators=(",", ":")) + ";\n")
print("Saved demo_data.js", round(Path("demo_data.js").stat().st_size / 1024), "KB")
