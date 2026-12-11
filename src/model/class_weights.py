import numpy as np
import pandas as pd
import torch


def compute_class_weights(target: pd.Series, num_classes: int) -> torch.Tensor:
    """
    Inverse-frequency class weights: rare classes (e.g. Severe) get larger
    weights so the loss doesn't ignore them. Computed from training data only.
    """
    counts = np.bincount(np.asarray(target, dtype=np.int64), minlength=num_classes)

    # used to avoid divide by zero if class is not in training data
    counts = np.maximum(counts, 1)
    weights = len(target) / (num_classes * counts)

    return torch.tensor(weights, dtype=torch.float32)
