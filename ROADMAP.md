# Project Roadmap: Label-Free Early Detection of Sensor Drift

Each stage is one notebook (or a small group of notebooks). Each builds on the one before.

| # | Stage | Notebook | What it does | Question it answers | Status |
|---|---|---|---|---|---|
| 0 | Setup | — | Python, libraries, VS Code, GitHub, gas data downloaded | "Is everything ready?" | ✅ Done |
| 1 | Explore the data | `01_explore_gas_data.ipynb` | Load the gas data, check quality, visualise drift (graphs + numbers) | "Does drift really exist in our data?" | ✅ Done |
| 2 | Baseline model | `02_gas_classifier.ipynb` | Train 4 classifiers (SVM, LogReg, RF, kNN) on batch 1 only; test on batches 2–10 in time order | "How much does drift damage a model?" | ✅ Done |
| 3 | Drift detectors | `03_drift_detectors.ipynb` | Build KS test, Isolation Forest, PCA reconstruction error (label-free) + ADWIN (needs labels) | "Can we catch drift without labels?" | ✅ Done |
| 4 | Experiments | `04_experiments_gas.ipynb` | Calibrate alarm thresholds; inject controlled drift (offset, gain, gradual); repeat with many seeds; measure delay, false alarms, precision, recall, lead time | "Which detector is best, and how early does it warn?" | ✅ Done |
| 5 | Second sensor type | `05_intel_lab.ipynb` | Same pipeline on Intel Berkeley Lab (temperature / humidity / light) | "Does it work on a different kind of sensor?" | ✅ Done |
| 6 | Third sensor type | `06_senseurcity.ipynb` | Same pipeline on SensEURCity low-cost air sensors | "Does it hold in real field deployments?" | ✅ Done |
| 7 | The fixer | `07_detect_and_retrain.ipynb` | When an alarm fires, retrain the model; show accuracy recovering | "Can we recover once drift is caught?" | ✅ Done |
| 8 | Website + live demo | `website/` | Results website with a live replay: drift → alarm → retrain → recovery, strategy switching, drift explorer | The demo for the presentation | ✅ Done |
| 9 | Report + presentation | `docs/` | Write-up with the 12 papers, method, results, limitations; slides | Final submission | ▶ Next |

**Rule:** finish each stage, understand it, save it to GitHub, then move on.
If time gets tight, stages 6 and 8 are the ones to shrink first.
