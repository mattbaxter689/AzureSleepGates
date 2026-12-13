import numpy as np
import pandas as pd
import pytest

from drift.config.drift_config import DetectionConfig, DriftConfig, PSIConfig
from drift.detection import ks_test, psi_for_column, run_drift_checks


@pytest.fixture
def rng():
    return np.random.default_rng(0)


@pytest.fixture
def config():
    return DriftConfig(psi=PSIConfig(), drift=DetectionConfig(threshold=0.25))


def test_psi_is_near_zero_for_identical_distributions(rng):
    x = rng.normal(0, 1, 5000)
    assert psi_for_column(x, x.copy()) == pytest.approx(0.0, abs=1e-6)


def test_psi_is_small_for_two_samples_of_same_distribution(rng):
    a, b = rng.normal(0, 1, 5000), rng.normal(0, 1, 5000)
    assert psi_for_column(a, b) < 0.10


def test_psi_flags_a_large_shift(rng):
    a, b = rng.normal(0, 1, 5000), rng.normal(2, 1, 5000)
    assert psi_for_column(a, b) > 0.25


def test_ks_test_detects_shift_but_not_same_distribution(rng):
    a = rng.normal(0, 1, 2000)
    _, p_same = ks_test(a, rng.normal(0, 1, 2000))
    _, p_shift = ks_test(a, rng.normal(1, 1, 2000))
    assert p_same > 0.01
    assert p_shift < 0.01


def test_run_drift_checks_stable_data(rng, config):
    train = pd.DataFrame({"x": rng.normal(10, 2, 5000)})
    baseline = {"x": {"mean": 10.0, "std": 2.0, "n": 5000}}

    results, drifted, missing = run_drift_checks(train, ["x"], config, baseline)

    assert drifted == []
    assert missing == 0
    assert results["x"]["drifted"] is False


def test_run_drift_checks_flags_drifted_feature(rng, config):
    # This path logs a warning; it used to crash on a typo in the config attribute
    train = pd.DataFrame({"x": rng.normal(20, 2, 5000)})  # mean moved 10 -> 20
    baseline = {"x": {"mean": 10.0, "std": 2.0, "n": 5000}}

    results, drifted, _ = run_drift_checks(train, ["x"], config, baseline)

    assert drifted == ["x"]
    assert results["x"]["drifted"] is True


def test_run_drift_checks_counts_missing_columns(rng, config):
    train = pd.DataFrame({"x": rng.normal(10, 2, 1000)})
    baseline = {"x": {"mean": 10.0, "std": 2.0, "n": 1000}}

    _, _, missing = run_drift_checks(train, ["x", "not_there"], config, baseline)

    assert missing == 1
