import numpy as np
import pytest
from scipy.special import softmax

from model.calibration import (
    apply_calibration,
    expected_calibration_error,
    fit_calibration,
    fit_temperature,
    nll,
)

N, K = 20_000, 4


@pytest.fixture
def rng():
    return np.random.default_rng(0)


def sample_labels(true_probs, rng):
    """Draw a label for each row from its true class probabilities."""
    cumulative = true_probs.cumsum(axis=1)
    u = rng.random((len(true_probs), 1))
    return (u > cumulative).sum(axis=1)


def test_fit_temperature_recovers_known_overconfidence(rng):
    z = rng.normal(size=(N, K))
    labels = sample_labels(softmax(z, axis=1), rng)

    overconfident_logits = 3.0 * z  # model is 3x too sure of itself

    assert fit_temperature(overconfident_logits, labels) == pytest.approx(3.0, rel=0.1)


def test_fit_temperature_is_about_one_when_already_calibrated(rng):
    z = rng.normal(size=(N, K))
    labels = sample_labels(softmax(z, axis=1), rng)

    assert fit_temperature(z, labels) == pytest.approx(1.0, rel=0.1)


def test_temperature_scaling_improves_nll_and_ece(rng):
    z = rng.normal(size=(N, K))
    labels = sample_labels(softmax(z, axis=1), rng)

    result = fit_calibration(3.0 * z, labels)

    assert result["metrics"]["val_nll_calibrated"] < result["metrics"]["val_nll_raw"]
    assert result["metrics"]["val_ece_calibrated"] < result["metrics"]["val_ece_raw"]


def test_temperature_does_not_change_argmax(rng):
    logits = rng.normal(size=(1000, K))
    calibration = {"temperature": 2.5, "logit_offset": [0.0] * K}

    probs = apply_calibration(logits, calibration)

    assert (probs.argmax(axis=1) == logits.argmax(axis=1)).all()


def test_prior_correction_undoes_class_weight_skew(rng):
    # A model trained with class weights w learns logits shifted by log(w).
    z = rng.normal(size=(N, K)) + np.array([1.0, 0.0, -1.0, -2.0])  # imbalanced priors
    labels = sample_labels(softmax(z, axis=1), rng)
    weights = np.array([0.5, 1.0, 3.0, 6.0])
    weighted_model_logits = z + np.log(weights)

    without = fit_calibration(weighted_model_logits, labels, class_weights=None)
    with_correction = fit_calibration(
        weighted_model_logits, labels, class_weights=weights
    )

    assert (
        with_correction["metrics"]["val_nll_calibrated"]
        < without["metrics"]["val_nll_calibrated"]
    )
    # and the corrected probabilities match the true ones
    probs = apply_calibration(weighted_model_logits, with_correction)
    assert np.abs(probs - softmax(z, axis=1)).max() < 0.05


def test_apply_calibration_without_artifact_is_plain_softmax(rng):
    logits = rng.normal(size=(10, K))
    assert np.allclose(apply_calibration(logits, None), softmax(logits, axis=1))


def test_probabilities_sum_to_one(rng):
    logits = rng.normal(size=(100, K))
    calibration = fit_calibration(logits, rng.integers(0, K, 100), np.ones(K))
    probs = apply_calibration(logits, calibration)
    assert np.allclose(probs.sum(axis=1), 1.0)


def test_ece_is_zero_for_perfect_confident_predictions():
    probs = np.eye(K)[[0, 1, 2, 3]]
    labels = np.array([0, 1, 2, 3])
    assert expected_calibration_error(probs, labels) == pytest.approx(0.0)


def test_nll_matches_manual_calculation():
    logits = np.log(np.array([[0.7, 0.3]]))
    assert nll(logits, np.array([0])) == pytest.approx(-np.log(0.7))
