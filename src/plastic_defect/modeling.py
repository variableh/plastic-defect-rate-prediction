"""Validation-based model selection, refitting, evaluation, and artifacts."""

from datetime import datetime, timezone
import json
from importlib.metadata import PackageNotFoundError, version
import platform

import joblib
import numpy as np
import pandas as pd
from catboost import CatBoostRegressor
from sklearn.dummy import DummyRegressor
from sklearn.metrics import mean_absolute_error

from . import __version__ as project_version
from .config import (
    CATBOOST_CONFIG,
    CATEGORICAL_FEATURES,
    DATE_COLUMN,
    FEATURES,
    OUTPUT_DIR,
    PRACTICAL_IMPROVEMENT_THRESHOLD_PP,
    RANDOM_SEED,
    TARGET_COLUMN,
)
from .data import model_inputs


def _catboost(**overrides) -> CatBoostRegressor:
    return CatBoostRegressor(**(CATBOOST_CONFIG | overrides))


def _package_versions() -> dict[str, str | None]:
    result = {}
    for package in (
        "numpy", "pandas", "scikit-learn", "catboost", "openpyxl", "joblib",
        "pytest", "jupyter", "matplotlib",
    ):
        try:
            result[package] = version(package)
        except PackageNotFoundError:
            result[package] = None
    return result


def train_evaluate(frame: pd.DataFrame, output_dir=OUTPUT_DIR) -> dict:
    """Train both candidates, select on Validation, then evaluate once on Test."""
    output_dir = output_dir
    model_dir = output_dir / "models"
    prediction_dir = output_dir / "predictions"
    model_dir.mkdir(parents=True, exist_ok=True)
    prediction_dir.mkdir(parents=True, exist_ok=True)

    train = frame.loc[frame.split.eq("Train")]
    validation = frame.loc[frame.split.eq("Validation")]
    test = frame.loc[frame.split.eq("Test")]
    if any(part.empty for part in (train, validation, test)):
        raise ValueError("Train, Validation, and Test must all contain rows")
    X_train, y_train = model_inputs(train), train[TARGET_COLUMN]
    X_validation, y_validation = model_inputs(validation), validation[TARGET_COLUMN]
    baseline = DummyRegressor(strategy="mean").fit(X_train, y_train)
    baseline_validation = baseline.predict(X_validation)
    validation_baseline_mae = mean_absolute_error(y_validation, baseline_validation)

    candidate = _catboost()
    candidate.fit(
        X_train,
        y_train,
        cat_features=list(CATEGORICAL_FEATURES),
        eval_set=(X_validation, y_validation),
        early_stopping_rounds=100,
        verbose=False,
    )
    cat_validation = candidate.predict(X_validation)
    validation_catboost_mae = mean_absolute_error(y_validation, cat_validation)
    best_tree_count = max(1, candidate.get_best_iteration() + 1)
    improvement = validation_baseline_mae - validation_catboost_mae
    selected_name = (
        "Global CatBoost"
        if improvement >= PRACTICAL_IMPROVEMENT_THRESHOLD_PP
        else "Baseline"
    )

    train_validation = frame.loc[frame.split.isin(["Train", "Validation"])]
    X_train_validation = model_inputs(train_validation)
    y_train_validation = train_validation[TARGET_COLUMN]
    final_baseline = DummyRegressor(strategy="mean").fit(X_train_validation, y_train_validation)
    final_catboost = _catboost(iterations=best_tree_count).fit(
        X_train_validation,
        y_train_validation,
        cat_features=list(CATEGORICAL_FEATURES),
        verbose=False,
    )

    X_test, y_test = model_inputs(test), test[TARGET_COLUMN]
    baseline_test = final_baseline.predict(X_test)
    cat_test = final_catboost.predict(X_test)
    selected_test = baseline_test if selected_name == "Baseline" else cat_test
    comparison = pd.DataFrame(
        [
            {"model": "Baseline", "validation_mae_percentage_points": validation_baseline_mae,
             "test_mae_percentage_points": mean_absolute_error(y_test, baseline_test)},
            {"model": "Global CatBoost", "validation_mae_percentage_points": validation_catboost_mae,
             "test_mae_percentage_points": mean_absolute_error(y_test, cat_test)},
        ]
    )
    comparison["selected_model"] = selected_name
    predictions = test[["original_row_index", DATE_COLUMN, *CATEGORICAL_FEATURES, TARGET_COLUMN]].copy()
    predictions = predictions.rename(columns={TARGET_COLUMN: "actual_rejection_rate"})
    predictions["baseline_prediction"] = baseline_test
    predictions["catboost_prediction"] = cat_test
    predictions["selected_model"] = selected_name
    predictions["selected_prediction"] = selected_test

    residuals = y_test.to_numpy() - selected_test
    absolute_errors = np.abs(residuals)
    errors = test[["original_row_index", DATE_COLUMN, "machine", TARGET_COLUMN]].copy()
    errors["predicted_rejection_rate"] = selected_test
    errors["absolute_error"] = absolute_errors
    errors = errors.rename(columns={TARGET_COLUMN: "actual_rejection_rate"})
    # nlargest(10) intentionally returns only ten records when maximum errors tie.
    top_errors = errors.nlargest(10, "absolute_error")
    error_summary = {
        "test_mae_percentage_points": float(absolute_errors.mean()),
        "median_absolute_error_percentage_points": float(np.median(absolute_errors)),
        "p90_absolute_error_percentage_points": float(np.quantile(absolute_errors, 0.90)),
        "maximum_absolute_error_percentage_points": float(absolute_errors.max()),
        "count_at_maximum_absolute_error": int(np.isclose(absolute_errors, absolute_errors.max()).sum()),
    }

    model_path = model_dir / ("selected_baseline.joblib" if selected_name == "Baseline" else "selected_catboost.cbm")
    if selected_name == "Baseline":
        joblib.dump(final_baseline, model_path)
    else:
        final_catboost.save_model(str(model_path))
    # Retain the non-selected CatBoost candidate for reproducibility/comparison.
    final_catboost.save_model(str(model_dir / "catboost_candidate.cbm"))
    comparison.to_csv(prediction_dir / "model_comparison.csv", index=False)
    predictions.to_csv(prediction_dir / "test_predictions.csv", index=False)
    top_errors.to_csv(prediction_dir / "top10_errors.csv", index=False)

    def date_range(part):
        return {"start": part[DATE_COLUMN].min().date().isoformat(),
                "end": part[DATE_COLUMN].max().date().isoformat(), "rows": int(len(part))}

    metadata = {
        "selected_model": selected_name,
        "selected_model_path": model_path.relative_to(output_dir).as_posix(),
        "features": list(FEATURES),
        "categorical_features": list(CATEGORICAL_FEATURES),
        "target_definition": "(Producto_rechazados / Produccion_total) * 100",
        "split_date_ranges": {name.lower(): date_range(part) for name, part in frame.groupby("split")},
        "evaluation_metrics": {
            "models": comparison.to_dict(orient="records"),
            "selected_model_test_error_analysis": error_summary,
            "catboost_validation_best_iteration": int(candidate.get_best_iteration()),
            "catboost_refit_tree_count": int(best_tree_count),
            "selection_rule": f"Select CatBoost only if Validation MAE improves by at least {PRACTICAL_IMPROVEMENT_THRESHOLD_PP} percentage points.",
        },
        "training_timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "python_version": platform.python_version(),
        "package_versions": _package_versions(),
        "random_seed": RANDOM_SEED,
        "project_version": project_version,
    }
    with (output_dir / "model_metadata.json").open("w", encoding="utf-8") as file:
        json.dump(metadata, file, indent=2)
    return {"selected_model": selected_name, "comparison": comparison,
            "predictions": predictions, "top_errors": top_errors,
            "error_summary": error_summary, "metadata": metadata}
