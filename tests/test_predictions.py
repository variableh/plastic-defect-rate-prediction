import joblib
import numpy as np
import pandas as pd
from sklearn.dummy import DummyRegressor

from plastic_defect.config import CATEGORICAL_FEATURES, FEATURES, NUMERICAL_FEATURES
from plastic_defect.predict import predict_orders


def test_prediction_requires_features_only_and_returns_finite_vector(tmp_path):
    X = pd.DataFrame([{**{name: 1.0 for name in NUMERICAL_FEATURES},
                       **{name: "known" for name in CATEGORICAL_FEATURES}}])
    model = DummyRegressor(strategy="constant", constant=5.2).fit(X, [5.2])
    model_path = tmp_path / "baseline.joblib"
    joblib.dump(model, model_path)
    # No rejection count, production count, or target is supplied.
    new_orders = pd.concat([X, X], ignore_index=True)
    output = predict_orders(new_orders, model_path)
    assert output.shape == (2, 1)
    assert output.columns.tolist() == ["predicted_rejection_rate"]
    assert np.isfinite(output.to_numpy()).all()
    assert output.iloc[0, 0] == 5.2


def test_prediction_rejects_missing_features(tmp_path):
    X = pd.DataFrame({name: [1.0] for name in FEATURES[:-1]})
    try:
        predict_orders(X, tmp_path / "unused.joblib")
    except ValueError as error:
        assert "missing" in str(error).lower()
    else:
        raise AssertionError("Missing prediction feature should fail")


def test_prediction_rejects_outcome_columns(tmp_path):
    X = pd.DataFrame([{**{name: 1.0 for name in NUMERICAL_FEATURES},
                       **{name: "known" for name in CATEGORICAL_FEATURES},
                       "rejected_products": 3}])
    try:
        predict_orders(X, tmp_path / "unused.joblib")
    except ValueError as error:
        assert "unexpected" in str(error).lower()
    else:
        raise AssertionError("Outcome columns must not be accepted as prediction input")
