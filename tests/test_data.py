import numpy as np
import pandas as pd
import pytest

from plastic_defect.config import CATEGORICAL_FEATURES, FEATURES, NUMERICAL_FEATURES
from plastic_defect.data import clean_and_build_target, model_inputs, temporal_split, validate_feature_columns


def sample_rows(n=10):
    rows = []
    for i in range(n):
        row = {column: float(i + 1) for column in NUMERICAL_FEATURES}
        row.update({column: f"{column}_{i % 2}" for column in CATEGORICAL_FEATURES})
        row.update(record_date=pd.Timestamp("2023-01-01") + pd.Timedelta(days=i),
                   rejected_products=1, total_production=10, original_row_index=i)
        rows.append(row)
    return pd.DataFrame(rows)


def test_target_is_percentage_of_rejected_over_total():
    frame = sample_rows(1)
    frame.loc[0, ["rejected_products", "total_production"]] = [2, 40]
    valid, _ = clean_and_build_target(frame)
    assert valid.loc[0, "rejection_rate"] == 5.0


def test_zero_or_invalid_production_rows_are_excluded():
    frame = sample_rows(4)
    frame.loc[0, "total_production"] = 0
    frame.loc[1, "total_production"] = np.nan
    frame.loc[2, "rejected_products"] = 11
    valid, counts = clean_and_build_target(frame)
    assert valid.original_row_index.tolist() == [3]
    assert counts["excluded_invalid_rows"] == 3


def test_missing_required_columns_fail_clearly():
    with pytest.raises(ValueError, match="Required modeling columns"):
        clean_and_build_target(sample_rows().drop(columns=[FEATURES[0]]))


def test_leakage_columns_are_rejected_and_inputs_are_exact_allowlist():
    with pytest.raises(ValueError, match="leakage"):
        validate_feature_columns((*FEATURES, "rejection_rate"))
    with pytest.raises(ValueError, match="reviewed feature set"):
        validate_feature_columns(FEATURES[:-1])
    assert list(model_inputs(sample_rows()).columns) == list(FEATURES)


def test_categorical_feature_definition_is_fixed():
    assert CATEGORICAL_FEATURES == ("machine", "shift", "product_name")


def test_temporal_split_keeps_dates_disjoint_and_ordered():
    split = temporal_split(sample_rows(30))
    ranges = split.groupby("split").record_date.agg(["min", "max"])
    assert ranges.loc["Train", "max"] < ranges.loc["Validation", "min"]
    assert ranges.loc["Validation", "max"] < ranges.loc["Test", "min"]
    assert set(split.split) == {"Train", "Validation", "Test"}
