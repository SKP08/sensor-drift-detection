# Label-Free Early Detection of Sensor Drift: A Cross-Domain Empirical Study

MITS-6800G Machine Learning — Final Project, Ontario Tech University

**Team:** Shubh Patel, Jenilkumar Pankajkumar Panchal
**Instructor:** Dr. Amirali Abari

## What this project does

Every physical sensor drifts over time: ageing, contamination and environmental
stress slowly change its readings, and machine learning models built on those
readings silently get worse. This project builds a sensor-agnostic monitoring
pipeline that watches only the unlabeled sensor readings and raises an alarm
when drift begins, before the downstream model fails, and then retrains the
model so its accuracy recovers.

The pipeline is evaluated on three public datasets from different sensing domains:

| Dataset | Sensors | Downstream task |
|---|---|---|
| UCI Gas Sensor Array Drift | 16 chemical (metal-oxide) gas sensors, 36 months | Gas classification |
| Intel Berkeley Research Lab | 54 wireless motes: temperature, humidity, light | Predict a sensor from its neighbours |
| SensEURCity | 85 low-cost air-quality units, 3 cities | Calibrate sensor to reference station |

Drift detectors compared: Kolmogorov–Smirnov test, Isolation Forest, PCA
reconstruction error (all label-free), against ADWIN on the model's error
stream (needs labels).

## Repository layout

```
data/        raw datasets (not uploaded; see "Getting the data")
notebooks/   step-by-step Jupyter notebooks
src/         reusable Python code (loaders, detectors, metrics)
results/     figures and tables produced by the experiments
papers/      reference papers (local only, not uploaded)
```

The project proposal is `Sensor Drift Proposal.pdf`.

## Getting the data

Datasets are not stored in this repository. Download them into `data/`:

- Gas: https://archive.ics.uci.edu/dataset/224/gas+sensor+array+drift+dataset → extract to `data/gas/`
- Intel Lab: https://db.csail.mit.edu/labdata/labdata.html → `data/intel/`
- SensEURCity: https://doi.org/10.5281/zenodo.7669644 → `data/senseurcity/`

## Setup

```
python -m pip install pandas numpy scipy scikit-learn matplotlib river jupyter
```
