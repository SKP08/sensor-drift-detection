"""
evaluation.py - run detectors over a stream and measure how well they did.

Shared by every experiment notebook (gas, Intel Lab, SensEURCity), so all
datasets are judged in exactly the same way.
"""
import numpy as np

from .detectors import ADWIN


def window_starts(n_readings, window):
    """Start positions of back-to-back windows: 0, W, 2W, ..."""
    return np.arange(0, n_readings - window + 1, window)


def window_alarms(detector, X_stream, window):
    """Run a label-free detector on every window. Returns one True/False per window."""
    return np.array([detector.alarm(X_stream[s:s + window]) for s in window_starts(len(X_stream), window)])


def confirm(alarms, k=2):
    """Persistence rule: an alarm only counts if the last k windows ALL raised an alarm.
    k=1 means 'raise the alarm on a single window'."""
    alarms = np.asarray(alarms, dtype=bool)
    if k <= 1:
        return alarms
    out = np.zeros_like(alarms)
    for i in range(k - 1, len(alarms)):
        out[i] = alarms[i - k + 1:i + 1].all()
    return out


def score_run(alarms, window, onset):
    """Compare window alarms with the known drift onset.

    Returns a dict with:
        false_alarms : alarm windows BEFORE the drift started (should be 0)
        clean_windows: how many windows were drift-free
        true_alarms  : alarm windows AFTER the drift started
        detected     : did any alarm happen after the onset?
        delay        : readings from onset until the end of the first alarm window (NaN if missed)
    """
    starts = window_starts(len(alarms) * window, window)
    before = starts < onset
    after = ~before
    first = np.flatnonzero(alarms & after)
    return {
        "false_alarms": int((alarms & before).sum()),
        "clean_windows": int(before.sum()),
        "true_alarms": int((alarms & after).sum()),
        "detected": bool(len(first)),
        "delay": float(starts[first[0]] + window - onset) if len(first) else np.nan,
    }


def adwin_first_alarms(errors, onset, delta=0.002):
    """Run ADWIN on the model's 0/1 error stream. Returns (false alarms before onset,
    delay of the first alarm after onset or NaN)."""
    adwin = ADWIN(delta=delta)
    alarms = [i for i, e in enumerate(errors) if adwin.update(e)]
    before = [i for i in alarms if i < onset]
    after = [i for i in alarms if i >= onset]
    return len(before), (after[0] + 1 - onset) if after else np.nan


def bootstrap_ci(values, stat=np.median, n_boot=2000, level=0.95, seed=0):
    """95% bootstrap confidence interval.

    Resample the values WITH replacement many times, compute the statistic each time,
    and take the middle 95% of those results. Returns (low, high), or (nan, nan) if empty."""
    values = np.asarray([v for v in values if not np.isnan(v)], dtype=float)
    if len(values) == 0:
        return np.nan, np.nan
    rng = np.random.default_rng(seed)
    boots = [stat(rng.choice(values, size=len(values), replace=True)) for _ in range(n_boot)]
    tail = (1 - level) / 2 * 100
    return float(np.percentile(boots, tail)), float(np.percentile(boots, 100 - tail))
