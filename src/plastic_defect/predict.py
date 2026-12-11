"""Prediction helpers for new orders containing model features only."""

from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from catboost import CatBoostRegressor

from .config import FEATURES, MODEL_DIR
from .data import model_inputs, validate_feature_columns


def predict_orders(input_frame: pd.DataFrame, model_path: str | Path | None = None) -> pd.DataFrame:
    """Predict with the selected baseline; outcomes are not required in input."""
    validate_feature_columns(FEATURES)
    if len(set(input_frame.columns)) != len(input_frame.columns):
        raise ValueError("Prediction input contains duplicate column names")
    unexpected = set(input_frame.columns) - set(FEATURES)
    missing = set(FEATURES) - set(input_frame.columns)
    if unexpected or missing:
        raise ValueError(
            f"Prediction input must contain exactly the reviewed model features; "
            f"missing={sorted(missing)}, unexpected={sorted(unexpected)}"
        )
    X = model_inputs(input_frame)
    if model_path is None:
        import json

        metadata_path = MODEL_DIR.parent / "model_metadata.json"
        if metadata_path.exists():
            metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
            path = MODEL_DIR.parent / metadata["selected_model_path"]
        else:
            path = MODEL_DIR / "selected_baseline.joblib"
    else:
        path = Path(model_path)
    if path.suffix.lower() == ".joblib":
        model = joblib.load(path)
    elif path.suffix.lower() == ".cbm":
        model = CatBoostRegressor()
        model.load_model(str(path))
    else:
        raise ValueError(f"Unsupported selected model artifact: {path.suffix}")
    values = np.asarray(model.predict(X), dtype=float)
    if values.shape != (len(X),) or not np.isfinite(values).all():
        raise ValueError("Model returned predictions with invalid shape or non-finite values")
    return pd.DataFrame({"predicted_rejection_rate": values}, index=input_frame.index)
