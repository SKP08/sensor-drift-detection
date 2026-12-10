"""
make_figures.py - draws every figure of the final report from the CSV files in ../results.
Run from the report folder:   python make_figures.py
All figures are produced by us from our own experiment outputs.
"""
import sys
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

RES = Path(sys.argv[1]) if len(sys.argv) > 1 else Path("../results")
OUT = Path("figures"); OUT.mkdir(exist_ok=True)
plt.rcParams.update({"font.size": 7, "axes.titlesize": 7.5, "axes.labelsize": 7, "legend.fontsize": 6.3,
                     "xtick.labelsize": 6.3, "ytick.labelsize": 6.3, "axes.spines.top": False,
                     "axes.spines.right": False, "axes.linewidth": .6, "lines.linewidth": 1.2,
                     "pdf.fonttype": 42, "font.family": "DejaVu Sans"})
COL, FULL = 3.33, 7.0
DET = ["KS test", "Isolation Forest", "PCA reconstruction", "ADWIN (needs labels)"]
DCOL = {"KS test": "#1b6ca8", "Isolation Forest": "#e08214", "PCA reconstruction": "#4d9221", "ADWIN (needs labels)": "#8c8c8c"}
SHORT = {"KS test": "KS", "Isolation Forest": "IForest", "PCA reconstruction": "PCA-RE", "ADWIN (needs labels)": "ADWIN"}
MONTHS = {1: "1-2", 2: "3-10", 3: "11-13", 4: "14-15", 5: "16", 6: "17-20", 7: "21", 8: "22-23", 9: "24-30", 10: "36"}

def save(fig, name):
    fig.savefig(OUT / f"{name}.pdf", bbox_inches="tight", pad_inches=0.02)
    plt.close(fig)

# ---- Fig: frozen models over time ------------------------------------------------------------
fr = pd.read_csv(RES / "02_frozen_model_results.csv")
rt = pd.read_csv(RES / "02_frozen_vs_retrained.csv")
fig, ax = plt.subplots(figsize=(COL, 1.9))
style = {"Logistic Regression": ("#1b6ca8", "o"), "SVM (RBF)": ("#b2182b", "s"), "Random Forest": ("#4d9221", "^"), "kNN": ("#e08214", "D")}
for m, (c, mk) in style.items():
    s = fr[fr.model == m]
    ax.plot(s.batch, s.accuracy * 100, marker=mk, ms=3, color=c, label=f"{m} (frozen)")
ax.plot(rt.batch, rt.retrained_acc, ls="--", marker="o", ms=3, mfc="white", color="black", label="Logistic Regression (retrained on previous batch)")
ax.axhline(100 / 6, color="grey", lw=.7, ls=":")
ax.text(2.05, 100 / 6 + 1.5, "chance (1/6)", color="grey", fontsize=6)
ax.set_xticks(range(2, 11)); ax.set_xticklabels([f"B{b}\n{MONTHS[b]}" for b in range(2, 11)])
ax.set_ylim(0, 100); ax.set_ylabel("Accuracy (%)"); ax.set_xlabel("Batch and month of recording")
ax.legend(ncol=2, frameon=False, loc="upper center", bbox_to_anchor=(.5, 1.32), handlelength=2.2, columnspacing=1)
save(fig, "fig_frozen")

# ---- Fig: real gas stream, accuracy per window + alarms ----------------------------------------
w = pd.read_csv(RES / "03_detector_windows.csv")
adwin_alarms = [1629, 3108, 3478, 6040, 9435, 10823]      # printed by notebook 03
mid = (w.start + w.end) / 2
fig, (a1, a2) = plt.subplots(2, 1, figsize=(FULL, 2.2), sharex=True, gridspec_kw={"height_ratios": [2.4, 1]})
for b, g in w.groupby("batch"):
    if b % 2 == 0:
        for a in (a1, a2): a.axvspan(g.start.min(), g.end.max(), color="#f0f0f0", lw=0)
    if g.end.max() - g.start.min() >= 200:
        a1.text((g.start.min() + g.end.max()) / 2, 103, f"B{b}", ha="center", fontsize=5.8, color="#555")
a1.plot(mid, w.accuracy * 100, color="black", lw=1)
a1.set_ylim(0, 110); a1.set_ylabel("Window\naccuracy (%)"); a1.set_yticks([0, 50, 100])
names = ["KS test", "Isolation Forest", "PCA reconstruction"]
for i, n in enumerate(names):
    al = w[w[n]]
    a2.scatter((al.start + al.end) / 2, np.full(len(al), 3 - i), s=4, marker="|", color=DCOL[n], lw=1)
a2.scatter(adwin_alarms, np.zeros(len(adwin_alarms)), s=30, marker="|", color=DCOL["ADWIN (needs labels)"], lw=1.4)
a2.set_yticks([3, 2, 1, 0]); a2.set_yticklabels(["KS", "IForest", "PCA-RE", "ADWIN"]); a2.set_ylim(-.7, 3.7)
a2.set_xlabel("Reading in the monitored stream"); a2.set_xlim(0, w.end.max())
a2.spines["left"].set_visible(False); a2.tick_params(axis="y", length=0)
save(fig, "fig_gas_stream")

# ---- Fig: detection rate per condition, three datasets ------------------------------------------
sets = [("Gas sensors (20 runs per bar)", "04_detection_rate.csv"), ("Indoor climate, Intel Lab (24 runs)", "05_detection_rate.csv"),
        ("Outdoor air quality, Zagreb (28 runs)", "06_detection_rate.csv")]
fig, axes = plt.subplots(3, 3, figsize=(FULL, 4.1), sharey=True)
for r, (title, f) in enumerate(sets):
    d = pd.read_csv(RES / f)
    for c, kind in enumerate(["offset", "gain", "gradual"]):
        ax = axes[r, c]; s = d[d.kind == kind].set_index("level").loc[["small", "medium", "large"]]
        x = np.arange(3)
        for i, det in enumerate(DET):
            ax.bar(x + (i - 1.5) * .2, s[det], width=.19, color=DCOL[det], label=SHORT[det] + (" (labels)" if "ADWIN" in det else ""))
        ax.set_xticks(x); ax.set_xticklabels(["small", "medium", "large"]); ax.set_ylim(0, 105)
        ax.set_yticks([0, 50, 100]); ax.grid(axis="y", lw=.3, color="#ddd"); ax.set_axisbelow(True)
        if r == 0: ax.set_title(f"{kind.capitalize()} drift", fontweight="bold")
        if c == 0: ax.set_ylabel(title.split(" (")[0].replace(", ", ",\n") + "\ndetected (%)")
axes[0, 0].legend(ncol=4, frameon=False, loc="lower center", bbox_to_anchor=(1.65, 1.22))
fig.subplots_adjust(hspace=.45, wspace=.08)
save(fig, "fig_detection_rates")

# ---- Fig: cross-domain scoreboard (detection vs false alarms) -----------------------------------
fig, ax = plt.subplots(figsize=(COL, 2.15))
mk = {"gas": ("o", "Gas"), "intel": ("s", "Indoor"), "city": ("^", "Outdoor")}
for key, f in [("gas", "04_scoreboard.csv"), ("intel", "05_scoreboard.csv"), ("city", "06_scoreboard.csv")]:
    d = pd.read_csv(RES / f).set_index("detector")
    for det in DET:
        ax.scatter(d.loc[det, "false-alarm runs (%)"], d.loc[det, "detection rate (%)"], marker=mk[key][0], s=26,
                   color=DCOL[det], edgecolor="black", lw=.4, zorder=3)
for det in DET: ax.scatter([], [], color=DCOL[det], s=20, label=SHORT[det])
for key in mk: ax.scatter([], [], marker=mk[key][0], color="white", edgecolor="black", s=20, label=mk[key][1])
ax.set_xlim(-4, 100); ax.set_ylim(-4, 100)
ax.set_xlabel("Drift-free runs with a false alarm (%)"); ax.set_ylabel("Injected drifts detected (%)")
ax.annotate("better", xy=(4, 96), xytext=(22, 78), fontsize=6, color="#444", arrowprops=dict(arrowstyle="->", color="#444", lw=.6))
ax.legend(ncol=2, frameon=False, loc="lower right", handletextpad=.3, columnspacing=.8)
ax.grid(lw=.3, color="#ddd"); ax.set_axisbelow(True)
save(fig, "fig_cross_domain")

# ---- Fig: Zagreb calibration drift per box -----------------------------------------------------
c = pd.read_csv(RES / "06_real_calibration_drift.csv")
p = c.pivot(index="box", columns="period", values="MAE")
p.columns = ["y2021", "y2020"] if p.columns[0].startswith("2021") else ["y2020", "y2021"]
p = p.sort_values("y2021")
fig, ax = plt.subplots(figsize=(COL, 1.85))
y = np.arange(len(p))
ax.hlines(y, p.y2020, p.y2021, color="#bbb", lw=1)
ax.scatter(p.y2020, y, color="#1b6ca8", s=14, zorder=3, label="Summer 2020 (same co-location)")
ax.scatter(p.y2021, y, color="#b2182b", s=14, zorder=3, label="Spring 2021 (nine months later)")
ax.set_yticks(y); ax.set_yticklabels(p.index, fontsize=5.4)
ax.set_xscale("log"); ax.set_xticks([4, 6, 10, 20, 35]); ax.set_xticklabels(["4", "6", "10", "20", "35"])
ax.xaxis.set_minor_formatter(matplotlib.ticker.NullFormatter())
ax.set_xlabel("Ozone calibration error, MAE (µg/m³, log scale)")
ax.legend(frameon=False, loc="lower center", bbox_to_anchor=(.45, 1.0), ncol=2, columnspacing=.8, handletextpad=.2)
save(fig, "fig_zagreb_calibration")

# ---- Fig: retraining strategies -------------------------------------------------------------------
roll = pd.read_csv(RES / "07_rolling_accuracy.csv")
fig, ax = plt.subplots(figsize=(COL, 1.75))
cols = {"Frozen (never retrain)": "#8c8c8c", "Fixed schedule (every 1,000)": "#e08214",
        "Detector-triggered (KS)": "#1b6ca8", "Always retrain (all labels)": "black"}
for n, cl in cols.items():
    ax.plot(np.arange(len(roll)), roll[n] * (100 if roll[n].max() <= 1.01 else 1), color=cl, lw=.9 if "Always" in n else 1.1,
            ls=":" if "Always" in n else "-", label=n)
ax.set_ylim(0, 102); ax.set_xlim(0, len(roll)); ax.set_ylabel("Rolling accuracy (%)"); ax.set_xlabel("Reading in the stream")
ax.legend(ncol=2, frameon=False, loc="upper center", bbox_to_anchor=(.5, 1.33), columnspacing=1)
save(fig, "fig_strategies_time")

s = pd.read_csv(RES / "07_strategy_summary.csv")
fig, ax = plt.subplots(figsize=(COL, 1.9))
pos = {"Frozen": (7, 0, "left"), "Schedule every 1,000": (7, -1, "left"), "Schedule every 2,000": (-3, -11, "right"),
       "Schedule every 3,000": (7, 0, "left"), "Detector (KS)": (-5, 9, "right"), "Detector (PCA)": (4, -13, "left"),
       "Always (all labels)": (4, 8, "right")}
for _, r in s.iterrows():
    det = r.strategy.startswith("Detector")
    ax.errorbar(r.labels_mean, r.accuracy_mean, yerr=r.accuracy_std, fmt="s" if det else "o", ms=4.5,
                color="#1b6ca8" if det else "#555", mec="black", mew=.4, capsize=1.5, lw=.7)
    dx, dy, ha = pos[r.strategy]
    ax.annotate(f"{r.strategy}: {r.accuracy_mean:.1f}%", (r.labels_mean, r.accuracy_mean), xytext=(dx, dy),
                textcoords="offset points", fontsize=5.6, ha=ha, va="center",
                fontweight="bold" if det else "normal")
ax.set_xscale("log"); ax.set_xlim(150, 30000); ax.set_ylim(45, 104)
ax.set_xticks([200, 1000, 5000, 20000]); ax.set_xticklabels(["200", "1,000", "5,000", "20,000"])
ax.set_xlabel("Labels used (log scale)"); ax.set_ylabel("Stream accuracy (%)")
ax.grid(lw=.3, color="#ddd"); ax.set_axisbelow(True)
save(fig, "fig_strategies_cost")
print("saved:", sorted(p.name for p in OUT.glob("*.pdf")))
