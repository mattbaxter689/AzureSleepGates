import numpy as np
import pandas as pd
import pytest

from data.preprocessing import TARGET_COL, clean, split


@pytest.fixture
def imbalanced_df():
    rng = np.random.default_rng(0)
    labels = ["Healthy"] * 1100 + ["Mild"] * 600 + ["Moderate"] * 200 + ["Severe"] * 100
    return pd.DataFrame({"feature": rng.normal(size=len(labels)), TARGET_COL: labels})


def test_split_sizes_are_roughly_70_15_15(imbalanced_df):
    train, val, test = split(imbalanced_df)
    n = len(imbalanced_df)
    assert len(train) == pytest.approx(0.70 * n, abs=2)
    assert len(val) == pytest.approx(0.15 * n, abs=2)
    assert len(test) == pytest.approx(0.15 * n, abs=2)


def test_split_has_no_overlap_and_loses_no_rows(imbalanced_df):
    train, val, test = split(imbalanced_df)
    all_idx = list(train.index) + list(val.index) + list(test.index)
    assert len(all_idx) == len(set(all_idx)) == len(imbalanced_df)


def test_split_preserves_class_proportions(imbalanced_df):
    overall = imbalanced_df[TARGET_COL].value_counts(normalize=True)
    for part in split(imbalanced_df):
        props = part[TARGET_COL].value_counts(normalize=True)
        for label, expected in overall.items():
            assert props[label] == pytest.approx(expected, abs=0.02)


def test_split_is_reproducible_for_same_seed(imbalanced_df):
    a = split(imbalanced_df, seed=1)[0].index
    b = split(imbalanced_df, seed=1)[0].index
    assert list(a) == list(b)


def test_clean_drops_person_id_and_imputes_nulls():
    df = pd.DataFrame(
        {
            "person_id": [1, 2, 3, 4],
            "age": [30.0, None, 50.0, 40.0],
            "occupation": ["  Driver ", "Nurse", None, "Driver"],
            TARGET_COL: ["Healthy", "Mild", "Healthy", "Severe"],
        }
    )
    out = clean(df)

    assert "person_id" not in out.columns
    assert out["age"].isnull().sum() == 0
    assert out.loc[1, "age"] == 40.0  # median of 30, 50, 40
    assert out["occupation"].isnull().sum() == 0
    assert out.loc[0, "occupation"] == "Driver"  # whitespace stripped
    assert out.loc[2, "occupation"] == "Driver"  # filled with mode


def test_clean_drops_columns_that_are_mostly_null():
    df = pd.DataFrame(
        {
            "person_id": range(4),
            "mostly_null": [None, None, None, 1.0],
            "age": [1.0, 2.0, 3.0, 4.0],
            TARGET_COL: ["Healthy"] * 4,
        }
    )
    assert "mostly_null" not in clean(df).columns
