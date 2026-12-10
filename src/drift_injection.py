"""
Synthetic drift injection with a known onset and strength.

Drift types (sensor fault models after Ni et al., 2009):
    offset  : reading + c * sigma          (sudden constant shift)
    gain    : reading * (1 + g)            (sensor becomes more/less sensitive)
    gradual : reading + c * sigma * t      (shift that grows slowly; t goes 0 -> 1)

sigma is the per-feature standard deviation of the reference data, so c is in units of
standard deviations.
"""
import numpy as np

# Strength levels
STRENGTHS = {
    "offset":  {"small": 0.25, "medium": 0.5, "large": 1.0},   # c, in standard deviations
    "gain":    {"small": 0.05, "medium": 0.10, "large": 0.20}, # g, as a fraction (5%, 10%, 20%)
    "gradual": {"small": 0.5, "medium": 1.0, "large": 2.0},    # c reached at the end of the stream
}


def inject_drift(X, onset, kind, strength, columns, sigma):
    """Return a copy of X with drift added from row `onset` onwards.

    X        : 2-D array (readings x features), in stream order
    onset    : index of the first drifted reading
    kind     : "offset", "gain" or "gradual"
    strength : the number c or g from STRENGTHS
    columns  : which feature columns drift (the affected sensors)
    sigma    : standard deviation of each feature on clean data
    """
    X = X.astype(float).copy()
    n_drift = len(X) - onset
    if n_drift <= 0 or strength == 0:
        return X
    cols = np.asarray(columns)
    if kind == "offset":
        X[onset:, cols] += strength * sigma[cols]
    elif kind == "gain":
        X[onset:, cols] *= (1 + strength)
    elif kind == "gradual":
        t = np.linspace(0, 1, n_drift)[:, None]            # 0 at onset -> 1 at the end
        X[onset:, cols] += strength * sigma[cols] * t
    else:
        raise ValueError(f"unknown drift type: {kind}")
    return X


def sensor_columns(sensors, features_per_sensor=8):
    """Column indices of whole sensors (sensor 0 -> columns 0-7, sensor 1 -> 8-15, ...)."""
    return [s * features_per_sensor + f for s in sensors for f in range(features_per_sensor)]
