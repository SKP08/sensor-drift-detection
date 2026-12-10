# Architecture

This document describes how the monitoring pipeline works and how the code is organised.

## Monitoring pipeline

The pipeline watches unlabelled sensor readings. Labels are requested only after an alarm.

```mermaid
flowchart LR
    A[Sensor stream<br/>unlabelled readings] --> B[Windows and features<br/>100 readings, 3 h or 1 day;<br/>neighbour residuals]
    B --> C[Label-free detectors<br/>KS test on PCA, Isolation Forest,<br/>PCA reconstruction error]
    C --> D[Alarm rule<br/>calibrated threshold,<br/>two windows in a row]
    D --> E[Drift alarm<br/>request 200 true labels]
    E --> F[Retrain<br/>new model and new reference data]
    F -. feedback .-> C
    F -. replaces .-> M[Downstream model in use]
    A --> M
```

Baseline for comparison: ADWIN watches the model's 0/1 errors. It needs the true label of every reading.

### Periods used in every experiment

| Period | Used for |
|---|---|
| Reference | Training the downstream model and fitting the detectors |
| Calibration | Setting alarm thresholds on drift-free data |
| Stream | Monitoring (with injected or real drift) |

## Code organisation

```mermaid
flowchart TB
    subgraph Data
        D1[UCI Gas Sensor Array Drift] --> L1[src/gas_data.py]
        D2[Intel Berkeley Research Lab] --> L2[src/intel_data.py]
        D3[SensEURCity Zagreb] --> L3[src/senseurcity_data.py]
    end
    subgraph Methods
        M1[src/detectors.py]
        M2[src/drift_injection.py]
        M3[src/evaluation.py]
        M4[src/retraining.py]
    end
    subgraph Experiments
        N[notebooks 01-07] --> R[results/*.csv and charts]
    end
    subgraph Presentation
        P1[report/make_figures.py] --> P2[report figures]
        P3[website/build_demo_data.py] --> P4[website/demo_data.js] --> P5[static website on Vercel]
    end
    Data --> Experiments
    Methods --> Experiments
    R --> P1
    R --> P3
```

| Module | Responsibility |
|---|---|
| `src/gas_data.py`, `src/intel_data.py`, `src/senseurcity_data.py` | Load and clean each dataset |
| `src/detectors.py` | KS, Isolation Forest and PCA detectors with calibration, and ADWIN |
| `src/drift_injection.py` | Offset, gain and gradual drift injection |
| `src/evaluation.py` | Window alarms, persistence rule, detection rate, delay, bootstrap intervals |
| `src/retraining.py` | Detect-and-retrain simulation with a label budget |
| `tests/` | Unit tests for the modules above, run automatically on every push |
