import numpy as np

from src.evaluation import confirm, score_run, bootstrap_ci


def test_confirm_needs_two_windows_in_a_row():
    alarms = [True, False, True, True, False, True]
    assert list(confirm(alarms, k=2)) == [False, False, False, True, False, False]
    assert list(confirm(alarms, k=1)) == alarms


def test_score_run_counts_false_alarms_and_delay():
    # 6 windows of 50 readings, drift starts at reading 150 (window index 3)
    alarms = np.array([False, True, False, False, True, True])
    r = score_run(alarms, window=50, onset=150)
    assert r["false_alarms"] == 1 and r["clean_windows"] == 3
    assert r["detected"] and r["true_alarms"] == 2
    assert r["delay"] == 100                                  # window 4 ends at reading 250


def test_score_run_missed_drift():
    r = score_run(np.zeros(4, dtype=bool), window=10, onset=20)
    assert not r["detected"] and np.isnan(r["delay"])


def test_bootstrap_ci_contains_the_median():
    values = np.arange(1, 101)
    low, high = bootstrap_ci(values)
    assert low <= np.median(values) <= high
