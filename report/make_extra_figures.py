"""
make_extra_figures.py - figures that need the raw datasets (gas, Intel) or per-run scores.
Run from the report folder of the repository:   python make_extra_figures.py
"""
import sys
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA

ROOT = Path(sys.argv[1]) if len(sys.argv) > 1 else Path("..")
RES = Path(sys.argv[2]) if len(sys.argv) > 2 else ROOT / "results"
sys.path.insert(0, str(ROOT))
OUT = Path("figures"); OUT.mkdir(exist_ok=True)
plt.rcParams.update({"font.size": 7, "axes.titlesize": 7.5, "axes.labelsize": 7, "legend.fontsize": 6.3,
                     "xtick.labelsize": 6.3, "ytick.labelsize": 6.3, "axes.spines.top": False,
                     "axes.spines.right": False, "axes.linewidth": .6, "lines.linewidth": 1.2,
                     "pdf.fonttype": 42, "font.family": "DejaVu Sans"})
COL = 3.33
DCOL = {"KS test": "#1b6ca8", "Isolation Forest": "#e08214", "PCA reconstruction": "#4d9221"}

def save(fig, name):
    fig.savefig(OUT / f"{name}.pdf", bbox_inches="tight", pad_inches=0.02)
    plt.close(fig)

# ---- Gas: how the readings move over time ------------------------------------------------------
from src.gas_data import load_gas_data, FEATURE_NAMES, GAS_NAMES, BATCH_MONTHS
df = load_gas_data(ROOT / "data" / "gas" / "Dataset")
fig, (a, b) = plt.subplots(1, 2, figsize=(COL * 2.1, 1.9), gridspec_kw={"width_ratios": [1, 1.1]})
cols = {"Ethanol": "#1b6ca8", "Acetone": "#b2182b", "Ammonia": "#4d9221", "Toluene": "#e08214"}
for g, c in cols.items():
    m = df[df.gas == g].groupby("batch")["s01_f1"].median()
    a.plot(m.index, m.values, marker="o", ms=3, color=c, label=g)
a.set_xticks(range(1, 11)); a.set_xlabel("Batch"); a.set_ylabel("Sensor 1, steady-state\nresponse (median)")
a.legend(frameon=False, fontsize=6, ncol=2); a.set_title("(a) Sensor 1 response by batch", loc="left")
X1 = df[df.batch == 1][FEATURE_NAMES].to_numpy()
sc = StandardScaler().fit(X1); pca = PCA(2).fit(sc.transform(X1))
shades = {1: "#bdbdbd", 3: "#6baed6", 7: "#2171b5", 10: "#08306b"}
for bt, c in shades.items():
    d = df[(df.batch == bt) & (df.gas == "Acetone")][FEATURE_NAMES].to_numpy()
    P = pca.transform(sc.transform(d))
    b.scatter(P[:, 0], P[:, 1], s=4, color=c, alpha=.7, lw=0, label=f"Batch {bt} (month {BATCH_MONTHS[bt]})")
b.set_xlabel("PC 1 (fitted on batch 1)"); b.set_ylabel("PC 2")
b.set_title("(b) Acetone readings, batch-1 PCA space", loc="left")
b.legend(frameon=False, fontsize=5.8, markerscale=2, loc="best")
lim = np.percentile(np.abs(pca.transform(sc.transform(df[df.gas == "Acetone"][FEATURE_NAMES].to_numpy()))), 99, axis=0)
b.set_xlim(-lim[0] * 1.05, lim[0] * 1.05); b.set_ylim(-lim[1] * 1.05, lim[1] * 1.05)
fig.subplots_adjust(wspace=.35)
save(fig, "fig_gas_explore")

# ---- Intel: which "failures" are real battery failures? -----------------------------------------
# Notebook 05 marks a failure at the first 3-hour block where a neighbour's median temperature exceeds
# 30 degC. On 13-14 March the whole lab reached 27-29 degC, so several healthy motes crossed 30 degC.
# A real failure is kept only if the mote reads more than 8 degC above the network median at that time.
from src.intel_data import load_intel, to_wide, load_locations, nearest_neighbours
raw = load_intel(ROOT / "data" / "intel")
temp = to_wide(raw, "temperature"); volt = to_wide(raw, "voltage")
net = temp.median(axis=1)
fails = pd.read_csv(RES / "05_real_failures.csv"); fails["failure time"] = pd.to_datetime(fails["failure time"])
fails = fails.drop(columns=["excess over network (°C)", "real failure"], errors="ignore")   # recomputed below
events = fails[["failing mote", "failure time"]].drop_duplicates()
dev = {}
for m, t in events.values:
    blk = slice(t, t + pd.Timedelta("3h"))
    dev[(m, t)] = temp.loc[blk, m].median() - net.loc[blk].median()
fails["excess over network (degC)"] = [dev[(m, t)] for m, t in fails[["failing mote", "failure time"]].values]
fails["real failure"] = fails["excess over network (degC)"] > 8
fails.to_csv(OUT / "intel_failures_checked.csv", index=False)
summary = fails.groupby(["real failure", "detector"])[["caught", "early warning", "alarm >24h before"]].mean() * 100
summary["clusters"] = fails.groupby(["real failure", "detector"]).size()
print(summary.round(1).to_string())
real = fails[fails["real failure"] & (fails.detector == "PCA reconstruction") & fails["early warning"]]
print("PCA early-warning lead (h): median", real["lead (h)"].median(), "range", real["lead (h)"].min(), real["lead (h)"].max())
print("real failing motes:", sorted(fails[fails["real failure"]]["failing mote"].unique()))

MOTE, FROM, TO = 6, "2004-03-16", "2004-03-21"
locs = load_locations(ROOT / "data" / "intel")
nb = nearest_neighbours(MOTE, [m for m in temp.columns if m != MOTE], locs, k=5)
t = temp.loc[FROM:TO]
fig, (a, b) = plt.subplots(2, 1, figsize=(COL, 2.2), sharex=True, gridspec_kw={"height_ratios": [2, 1]})
a.plot(t.index, t[nb].median(axis=1), color="#8c8c8c", lw=1, label="Median of its 5 nearest neighbours")
a.plot(t.index, t[MOTE], color="#b2182b", lw=1, label=f"Mote {MOTE}")
a.set_ylabel("Temperature (°C)"); a.legend(frameon=False, loc="upper left")
b.plot(volt.loc[FROM:TO].index, volt.loc[FROM:TO][MOTE], color="black", lw=1)
b.set_ylabel("Battery (V)")
b.xaxis.set_major_formatter(matplotlib.dates.DateFormatter("%b %d"))
save(fig, "fig_intel_failure")

# ---- Intel: detection versus false alarms for different safety margins -----------------------------
runs = pd.read_csv(RES / "05_experiment_runs.csv")
WINDOW = 36
def parse(s):
    return np.array(s.replace("[", " ").replace("]", " ").split(), dtype=float)
def confirm(a, k=2):
    out = np.zeros_like(a)
    for i in range(k - 1, len(a)):
        out[i] = a[i - k + 1:i + 1].all()
    return out.astype(bool)
rows = []
for m in [1.1, 1.5, 2, 3, 5, 10]:
    for det in DCOL:
        det_hits, fa_hits = [], []
        for _, r in runs.iterrows():
            rel = parse(r[f"{det}|relative"]); al = confirm(rel > m)
            after = np.arange(len(al)) * WINDOW >= r.onset
            if r.kind == "none":
                fa_hits.append(al.any())
            else:
                det_hits.append((al & after).any())
        rows.append({"margin": m, "detector": det, "det": 100 * np.mean(det_hits), "fa": 100 * np.mean(fa_hits)})
curve = pd.DataFrame(rows)
curve.to_csv(OUT / "intel_margin_sweep.csv", index=False)
fig, ax = plt.subplots(figsize=(COL, 1.9))
for det, c in DCOL.items():
    s = curve[curve.detector == det].sort_values("margin")
    ax.plot(s.fa, s.det, marker="o", ms=3, color=c, label=det)
    for _, r in s.iterrows():
        if r.margin in (1.1, 3, 10) and det == "PCA reconstruction":
            ax.annotate(f"×{r.margin:g}", (r.fa, r.det), xytext=(3, 3), textcoords="offset points", fontsize=5.5, color=c)
ax.set_xlabel("Drift-free runs with a false alarm (%)"); ax.set_ylabel("Injected drifts detected (%)")
ax.set_xlim(-3, 103); ax.set_ylim(-3, 103); ax.grid(lw=.3, color="#ddd"); ax.set_axisbelow(True)
ax.legend(frameon=False, loc="lower right")
save(fig, "fig_intel_tradeoff")
print(curve.round(1).to_string())

# ---- Gas: confusion matrices of the frozen model --------------------------------------------------
from sklearn.pipeline import make_pipeline
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import confusion_matrix
b1 = df[df.batch == 1]
clf = make_pipeline(StandardScaler(), LogisticRegression(C=100, max_iter=5000)).fit(b1[FEATURE_NAMES], b1.gas_id)
names = ["Ethanol", "Ethylene", "Ammonia", "Acetald.", "Acetone", "Toluene"]
fig, axes = plt.subplots(1, 2, figsize=(COL, 1.75))
for ax, bt in zip(axes, [2, 8]):
    d = df[df.batch == bt]
    cm = confusion_matrix(d.gas_id, clf.predict(d[FEATURE_NAMES]), labels=sorted(GAS_NAMES), normalize="true") * 100
    ax.imshow(cm, cmap="Blues", vmin=0, vmax=100)
    for i in range(6):
        for j in range(6):
            if cm[i, j] >= 0.5:
                ax.text(j, i, f"{cm[i, j]:.0f}", ha="center", va="center", fontsize=4.8, color="white" if cm[i, j] > 60 else "black")
    ax.set_xticks(range(6)); ax.set_yticks(range(6))
    ax.set_xticklabels(names, rotation=90, fontsize=5); ax.set_yticklabels(names if bt == 2 else [], fontsize=5)
    ax.set_title(f"Batch {bt} (month {BATCH_MONTHS[bt]})", fontsize=6.5)
    ax.set_xlabel("Predicted", fontsize=6)
    for sp in ax.spines.values(): sp.set_visible(False)
axes[0].set_ylabel("True gas", fontsize=6)
fig.subplots_adjust(wspace=.08)
save(fig, "fig_confusion")
