import numpy as np

from src.detectors import KSDetector, IsolationForestDetector, PCAReconstructionDetector, ADWIN


def correlated_data(n, shift=0.0, seed=0):
    """Six features driven by two hidden factors, like co-located sensors."""
    mixing = np.random.default_rng(123).normal(size=(2, 6))   # the same sensor layout every time
    rng = np.random.default_rng(seed)
    X = rng.normal(size=(n, 2)) @ mixing + 0.1 * rng.normal(size=(n, 6))
    X[:, 0] += shift
    return X


def check(detector, calibrate_kwargs):
    ref, cal = correlated_data(600, seed=0), correlated_data(600, seed=1)
    detector.fit(ref)
    detector.calibrate(cal, **calibrate_kwargs)
    clean = correlated_data(100, seed=2)
    drifted = correlated_data(100, shift=3.0, seed=3)
    return detector.alarm(clean), detector.alarm(drifted)


def test_ks_detector_flags_shift_but_not_clean_data():
    clean, drifted = check(KSDetector(n_components=4), {"window_size": 100})
    assert not clean and drifted


def test_pca_detector_flags_broken_correlation():
    clean, drifted = check(PCAReconstructionDetector(), {"window_size": 100, "n_windows": 200})
    assert not clean and drifted


def test_isolation_forest_flags_large_shift():
    clean, drifted = check(IsolationForestDetector(n_estimators=100), {"window_size": 100, "n_windows": 200})
    assert not clean and drifted


def test_adwin_detects_jump_in_error_rate():
    rng = np.random.default_rng(0)
    errors = np.concatenate([rng.random(500) < 0.05, rng.random(500) < 0.5])
    adwin = ADWIN()
    alarms = [i for i, e in enumerate(errors) if adwin.update(e)]
    assert alarms and alarms[0] >= 500                        # no alarm before the change
