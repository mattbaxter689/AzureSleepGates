from itertools import pairwise
import numpy as np
from scipy.optimize import minimize_scalar
from scipy.special import log_softmax, softmax


def nll(logits: np.ndarray, labels: np.ndarray) -> float:
    """
    Plain negative log-likelihood. Unweighted and unsmoothed
    """

    log_probs = log_softmax(logits, axis=1)
    return float(-log_probs[np.arange(len(labels)), labels].mean())


def expected_calibration_error(
    probs: np.ndarray, labels: np.ndarray, n_bins: int = 15
) -> float:
    """
    Top-label ECE. Gap between confidence and accuracy, averaged over bins
    """

    confidence = probs.max(axis=1)
    correct = probs.argmax(axis=1) == labels
    edges = np.linspace(0.0, 1.0, n_bins + 1)

    ece = 0.0
    for lo, hi in pairwise(edges):
        in_bin = (confidence > lo) & (confidence <= hi)
        if in_bin.any():
            ece += in_bin.mean() * abs(
                correct[in_bin].mean() - confidence[in_bin].mean()
            )
    return float(ece)


def fit_temperature(
    logits: np.ndarray, labels: np.ndarray, bounds: tuple[float, float] = (0.05, 20.0)
) -> float:
    """
    Find T > 0 minimising the negative log-likelihood of softmax(logits/T). Optimizes log T
    to keep T > 0
    """
    result = minimize_scalar(
        lambda log_t: nll(logits / np.exp(log_t), labels),
        bounds=(np.log(bounds[0]), np.log(bounds[1])),
        method="bounded",
    )

    return float(np.exp(result.x))


def fit_calibration(
    logits: np.ndarray, labels: np.ndarray, class_weights: np.ndarray | None = None
) -> dict:
    """
    Fit prior correction and temperature on validation logits

    Returns dict containing the temperature, offset and metrics
    """

    num_classes = logits.shape[1]
    if class_weights is None:
        offset = np.zeros(num_classes)
    else:
        # Need the negative log to enable temperature minimization
        # just provides more freedom to search without worry
        offset = -np.log(np.asarray(class_weights, dtype=np.float64))

    corrected = logits + offset
    temperature = fit_temperature(corrected, labels)

    raw_probs = softmax(logits, axis=1)
    calibrated_probs = softmax(corrected / temperature, axis=1)

    return {
        "temperature": temperature,
        "logit_offset": offset.tolist(),
        "metrics": {
            "val_nll_raw": nll(logits, labels),
            "val_nll_calibrated": nll(corrected / temperature, labels),
            "val_ece_raw": expected_calibration_error(raw_probs, labels),
            "val_ece_calibrated": expected_calibration_error(calibrated_probs, labels),
        },
    }


def apply_calibration(logits: np.ndarray, calibration: dict | None) -> np.ndarray:
    """
    Calibrated probabilities fromraw logits. No calibration means plain softmax
    """
    if calibration is None:
        return softmax(logits, axis=1)

    offset = np.asarray(calibration["logit_offset"], dtype=np.float64)
    return softmax((logits + offset) / calibration["temperature"], axis=1)
