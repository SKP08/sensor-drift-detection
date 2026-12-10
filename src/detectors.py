"""
Drift detectors.

Label-free (use only the sensor readings):
    KSDetector              - Kolmogorov-Smirnov tests on PCA components (Rabanser et al., 2019)
    IsolationForestDetector - mean anomaly score of the window (Liu et al., 2008)
    PCAReconstructionDetector - median PCA reconstruction error of the window

Label-based:
    ADWIN                   - adaptive window on the model's error stream (Bifet & Gavalda, 2007)

Common interface of the label-free detectors:
    fit(X_reference)            fit on drift-free reference data
    score(X_window)             drift score of one window
    calibrate(X_calib, ...)     set the alarm threshold from drift-free data
    alarm(X_window)             bool
"""
import numpy as np
from scipy.stats import ks_2samp
from sklearn.decomposition import PCA
from sklearn.ensemble import IsolationForest
from sklearn.preprocessing import StandardScaler


class _WindowDetector:
    """Base class: threshold calibration on drift-free windows."""

    higher_is_drift = True
    threshold = None

    def calibrate(self, X_calib, window_size, n_windows=500, false_alarm_rate=0.01, seed=0):
        """Threshold from randomly sampled windows of drift-free data, set so that a share
        `false_alarm_rate` of them would raise an alarm."""
        rng = np.random.default_rng(seed)
        scores = []
        for _ in range(n_windows):
            idx = rng.choice(len(X_calib), size=window_size, replace=True)
            scores.append(self.score(X_calib[idx]))
        q = 1 - false_alarm_rate if self.higher_is_drift else false_alarm_rate
        self.threshold = float(np.quantile(scores, q))
        self.calib_scores = np.array(scores)
        return self.threshold

    def calibrate_blocks(self, X_calib, window_size, margin=None):
        """Threshold from consecutive, non-overlapping windows of drift-free data.

        Used for autocorrelated time series, where windows of consecutive readings vary
        more than windows of randomly sampled readings. The threshold is placed beyond
        the most extreme calibration window:
            higher-is-drift scores : threshold = largest calibration score x margin (default 1.1)
            KS p-values            : threshold = smallest calibration p-value / margin (default 2)
        """
        starts = range(0, len(X_calib) - window_size + 1, window_size)
        scores = np.array([self.score(X_calib[s:s + window_size]) for s in starts])
        if self.higher_is_drift:
            self.threshold = float(scores.max() * (1.1 if margin is None else margin))
        else:
            self.threshold = float(scores.min() / (2.0 if margin is None else margin))
        self.calib_scores = scores
        return self.threshold

    def alarm(self, X_window):
        s = self.score(X_window)
        return s > self.threshold if self.higher_is_drift else s < self.threshold


class KSDetector(_WindowDetector):
    """Two-sample KS test on each of k PCA components (fitted on the reference data).
    Score: smallest p-value x k (Bonferroni). Lower score means stronger evidence of drift."""

    higher_is_drift = False

    def __init__(self, n_components=10):
        self.n_components = n_components

    def fit(self, X_ref):
        self.scaler = StandardScaler().fit(X_ref)
        self.pca = PCA(n_components=self.n_components).fit(self.scaler.transform(X_ref))
        self.ref = self.pca.transform(self.scaler.transform(X_ref))
        return self

    def score(self, X_window):
        Z = self.pca.transform(self.scaler.transform(X_window))
        p_values = [ks_2samp(self.ref[:, j], Z[:, j]).pvalue for j in range(self.n_components)]
        return min(1.0, min(p_values) * self.n_components)      # Bonferroni-corrected p-value

    def calibrate(self, X_calib=None, window_size=None, alpha=0.05, **kwargs):
        """Use the significance level directly as the threshold."""
        self.threshold = alpha
        return alpha


class IsolationForestDetector(_WindowDetector):
    """Isolation Forest fitted on reference data. Score: mean anomaly score of the window
    (higher is more anomalous)."""

    def __init__(self, n_estimators=200, seed=0):
        self.n_estimators = n_estimators
        self.seed = seed

    def fit(self, X_ref):
        self.scaler = StandardScaler().fit(X_ref)
        self.forest = IsolationForest(n_estimators=self.n_estimators, random_state=self.seed)
        self.forest.fit(self.scaler.transform(X_ref))
        return self

    def score(self, X_window):
        # score_samples is higher for normal points; negate
        return float(-self.forest.score_samples(self.scaler.transform(X_window)).mean())


class PCAReconstructionDetector(_WindowDetector):
    """PCA fitted on reference data. Score: median squared reconstruction error over the window."""

    def __init__(self, variance_kept=0.90):
        self.variance_kept = variance_kept

    def fit(self, X_ref):
        self.scaler = StandardScaler().fit(X_ref)
        self.pca = PCA(n_components=self.variance_kept).fit(self.scaler.transform(X_ref))
        return self

    def errors(self, X):
        Z = self.scaler.transform(X)
        Z_rebuilt = self.pca.inverse_transform(self.pca.transform(Z))
        return ((Z - Z_rebuilt) ** 2).mean(axis=1)

    def score(self, X_window):
        return float(np.median(self.errors(X_window)))


class ADWIN:
    """ADWIN (ADaptive WINdowing), Bifet & Gavalda (2007).

    Feed it one number at a time (here: 1 if the model was wrong, 0 if right).
    It keeps a window of recent values. After each new value it checks every way of
    splitting the window into an OLD part and a NEW part. If the two averages differ
    by more than a statistical bound (epsilon_cut), the old part is dropped and a
    change is signalled.

        m          = 1 / (1/n_old + 1/n_new)        (harmonic mean of the two sizes)
        delta'     = delta / n                       (n = window length)
        epsilon_cut = sqrt( (1 / (2m)) * ln(4 / delta') )
    """

    def __init__(self, delta=0.002, min_part=30, max_window=2000):
        self.delta = delta
        self.min_part = min_part
        self.max_window = max_window
        self.window = []

    def update(self, value):
        self.window.append(float(value))
        if len(self.window) > self.max_window:
            self.window.pop(0)
        return self._check()

    def _check(self):
        w = np.array(self.window)
        n = len(w)
        if n < 2 * self.min_part:
            return False
        splits = np.arange(self.min_part, n - self.min_part + 1)
        csum = np.cumsum(w)
        n_old = splits
        n_new = n - splits
        mean_old = csum[splits - 1] / n_old
        mean_new = (csum[-1] - csum[splits - 1]) / n_new
        m = 1.0 / (1.0 / n_old + 1.0 / n_new)
        eps_cut = np.sqrt((1.0 / (2 * m)) * np.log(4.0 * n / self.delta))
        changed = np.abs(mean_old - mean_new) > eps_cut
        if changed.any():
            cut = splits[np.argmax(changed)]       # drop data before the change point
            self.window = self.window[cut:]
            return True
        return False

    @property
    def mean(self):
        return float(np.mean(self.window)) if self.window else 0.0
