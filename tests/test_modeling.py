from pathlib import Path

import numpy as np
import pandas as pd

from plastic_defect.config import CATEGORICAL_FEATURES, NUMERICAL_FEATURES
from plastic_defect.data import clean_and_build_target, temporal_split
from plastic_defect.modeling import train_evaluate


def test_training_outputs_and_metadata_on_small_synthetic_data(tmp_path: Path):
    rows = []
    for i in range(90):
        row = {column: float(i % 7) for column in NUMERICAL_FEATURES}
        row.update({column: f"{column}_{i % 3}" for column in CATEGORICAL_FEATURES})
        row.update(record_date=pd.Timestamp("2023-01-01") + pd.Timedelta(days=i),
                   rejected_products=5 + i % 3, total_production=100,
                   original_row_index=i)
        rows.append(row)
    valid, _ = clean_and_build_target(pd.DataFrame(rows))
    result = train_evaluate(temporal_split(valid), tmp_path)
    assert result["selected_model"] in {"Baseline", "Global CatBoost"}
    assert len(result["predictions"]) > 0
    assert np.isfinite(result["predictions"]["selected_prediction"]).all()
    assert (tmp_path / "model_metadata.json").exists()
    assert (tmp_path / "predictions" / "model_comparison.csv").exists()
