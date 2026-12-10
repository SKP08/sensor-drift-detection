import numpy as np
import pytest

from src.drift_injection import inject_drift, sensor_columns


def make_data(n=100, d=4, seed=0):
    rng = np.random.default_rng(seed)
    X = rng.normal(size=(n, d))
    return X, X.std(axis=0)


def test_offset_moves_only_chosen_columns_after_onset():
    X, sigma = make_data()
    out = inject_drift(X, onset=50, kind="offset", strength=1.0, columns=[1], sigma=sigma)
    assert np.allclose(out[:50], X[:50])                       # nothing changes before the onset
    assert np.allclose(out[50:, 1] - X[50:, 1], sigma[1])      # column 1 shifted by one sigma
    assert np.allclose(out[:, [0, 2, 3]], X[:, [0, 2, 3]])     # other columns untouched


def test_gain_multiplies_values():
    X, sigma = make_data()
    out = inject_drift(X, onset=10, kind="gain", strength=0.2, columns=[0], sigma=sigma)
    assert np.allclose(out[10:, 0], X[10:, 0] * 1.2)


def test_gradual_starts_at_zero_and_ends_at_full_strength():
    X, sigma = make_data()
    out = inject_drift(X, onset=40, kind="gradual", strength=2.0, columns=[2], sigma=sigma)
    shift = out[40:, 2] - X[40:, 2]
    assert shift[0] == pytest.approx(0.0)
    assert shift[-1] == pytest.approx(2.0 * sigma[2])
    assert np.all(np.diff(shift) >= -1e-12)                    # grows steadily


def test_input_is_not_modified_and_unknown_kind_fails():
    X, sigma = make_data()
    copy = X.copy()
    inject_drift(X, onset=0, kind="offset", strength=1.0, columns=[0], sigma=sigma)
    assert np.array_equal(X, copy)
    with pytest.raises(ValueError):
        inject_drift(X, onset=0, kind="spike", strength=1.0, columns=[0], sigma=sigma)


def test_sensor_columns_maps_sensors_to_feature_columns():
    assert list(sensor_columns([0, 2], features_per_sensor=8)) == list(range(0, 8)) + list(range(16, 24))
