# Label-Free Early Detection of Sensor Drift: A Cross-Domain Empirical Study

MITS-6800G Machine Learning — Final Project, Ontario Tech University

**Team:** Shubh Patel, Jenilkumar Pankajkumar Panchal
**Instructor:** Dr. Amirali Abari

**Live website and demo:** https://sensor-drift-watch.vercel.app

## What this project does

Every physical sensor drifts over time: ageing, contamination and environmental
stress slowly change its readings, and machine learning models built on those
readings silently get worse. This project builds a sensor-agnostic monitoring
pipeline that watches only the unlabeled sensor readings, raises an alarm when
drift begins, before the downstream model fails, and then retrains the model so
its accuracy recovers.

The pipeline is evaluated on three public datasets from different sensing domains:

| Dataset | Sensors used | Downstream task |
|---|---|---|
| UCI Gas Sensor Array Drift | 16 metal-oxide gas sensors, 13,910 readings, 36 months | Gas classification (6 gases) |
| Intel Berkeley Research Lab | 54 wireless motes, temperature and humidity, 5 weeks | Predict a sensor from its neighbours |
| SensEURCity (Zagreb) | 14 low-cost O₃/NO₂ units co-located with a reference station, 2020 and 2021 | Calibrate the sensor to the reference station |

Drift detectors compared: Kolmogorov–Smirnov test on PCA components, Isolation
Forest, and PCA reconstruction error (all label-free), against ADWIN on the
model's error stream (requires labels).

## Main results

| | Gas sensors | Indoor climate (Intel) | Outdoor air (Zagreb) |
|---|---|---|---|
| KS test | **81% detected, 0% false alarms** | 36% / 33% | **53% / 39%** |
| Isolation Forest | 51% / 5% | 0% / 0% | 0% / 0% |
| PCA reconstruction | 71% / 5% | **76% / 17%** | **29% / 4%** |
| ADWIN (needs labels) | 11% / 0% | 86% / 92% | 25% / 0% |

*Detection rate on injected drift / share of drift-free runs with a false alarm.*

- **No single detector is best for every sensor type:** KS for gas sensors, PCA
  reconstruction for indoor climate, and a sensitivity/false-alarm trade-off outdoors.
- **Real drift:** the Zagreb ozone calibration error rose from MAE 5.0 to 13.0
  (R² 0.78 → −0.04) nine months later; the KS test flagged 80% of 2021 days
  versus 7% of 2020 days, without labels.
- **Detect and retrain:** retraining only when the KS detector raises an alarm kept
  93.4% accuracy with 1,862 labels, versus 52.2% for a frozen model and 96.5% for
  retraining after every window (13,622 labels), averaged over 5 runs.

## Repository layout

```
notebooks/   step-by-step Jupyter notebooks (run in order)
src/         reusable Python code (data loaders, detectors, drift injection, evaluation, retraining)
results/     figures and tables produced by the notebooks
website/     the results website and live replay (deployed on Vercel)
report/      scripts that draw the report figures and check the real battery failures
tests/       unit tests for the src modules (run with: pytest tests)
docs/        architecture of the pipeline and the code
data/        raw datasets (not uploaded; see "Getting the data")
```

| Notebook | Content |
|---|---|
| `01_explore_gas_data` | Visualising drift in the gas sensor data |
| `02_gas_classifier` | Classifier trained in month 1, tested on later months |
| `03_drift_detectors` | Label-free detectors vs ADWIN on the real gas stream |
| `04_experiments_gas` | Controlled drift injection (offset, gain, gradual), 200 runs |
| `05_intel_lab` | Indoor sensors: neighbour residuals, false-alarm fix, real battery failures |
| `06_senseurcity` | Outdoor air-quality sensors: real calibration drift, 3-domain comparison |
| `07_detect_and_retrain` | When to retrain: frozen, scheduled, detector-triggered, always |

The project proposal is `Sensor Drift Proposal.pdf`.

## Getting the data

Datasets are not stored in this repository. Download them into `data/`:

- Gas: https://archive.ics.uci.edu/dataset/224/gas+sensor+array+drift+dataset → extract to `data/gas/`
- Intel Lab: https://db.csail.mit.edu/labdata/labdata.html → `data/intel/` (`data.txt.xz` and `mote_locs.txt`)
- SensEURCity: https://doi.org/10.5281/zenodo.7669644 → extract to `data/senseurcity/`

## Setup and running

```
python -m pip install -r requirements.txt
```

Open the notebooks in VS Code or Jupyter and run them in order. ADWIN is
implemented in `src/detectors.py`, so no extra drift library is needed.

To rebuild the website data after re-running the notebooks:

```
cd website
python build_demo_data.py
```
