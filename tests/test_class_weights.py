import pandas as pd
import pytest

torch = pytest.importorskip("torch")

from model.class_weights import compute_class_weights


def test_rarer_classes_get_larger_weights():
    target = pd.Series([0] * 70 + [1] * 20 + [2] * 10)
    w = compute_class_weights(target, num_classes=3)
    assert w[2] > w[1] > w[0]


def test_weights_match_inverse_frequency_formula():
    target = pd.Series([0] * 50 + [1] * 50)
    w = compute_class_weights(target, num_classes=2)
    # n_samples / (n_classes * count) = 100 / (2 * 50) = 1.0
    assert torch.allclose(w, torch.tensor([1.0, 1.0]))


def test_balanced_weighted_class_counts_are_equal():
    target = pd.Series([0] * 80 + [1] * 20)
    w = compute_class_weights(target, num_classes=2)
    # weight * count should be the same for every class
    assert w[0].item() * 80 == pytest.approx(w[1].item() * 20)


def test_missing_class_does_not_divide_by_zero():
    target = pd.Series([0] * 10 + [1] * 10)  # class 2 never appears
    w = compute_class_weights(target, num_classes=3)
    assert torch.isfinite(w).all()
    assert w.shape == (3,)
