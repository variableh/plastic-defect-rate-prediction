"""Loading, cleaning, target construction, and temporal splitting."""

from pathlib import Path

import numpy as np
import pandas as pd

from .config import (
    CATEGORICAL_FEATURES,
    DATE_COLUMN,
    FEATURES,
    FORBIDDEN_FEATURES,
    NUMERICAL_FEATURES,
    PRODUCTION_COLUMN,
    REJECTED_COLUMN,
    SPLIT_FRACTIONS,
    TARGET_COLUMN,
)

SOURCE_COLUMN_MAP = {
    "Fecha_registro": DATE_COLUMN,
    "Maquina": "machine",
    "Turno": "shift",
    "Nombre_producto": "product_name",
    "Producto_rechazados": REJECTED_COLUMN,
    "Produccion_total": PRODUCTION_COLUMN,
    "Presion_inyeccion_bares": "injection_pressure_bar",
    "Presion_retencion_bares": "holding_pressure_bar",
    "Temp_mat_fundido": "melt_temperature",
    "Temp_molde_centigrados": "mold_temperature_celsius",
    "Velocidad_de_Inyección_mm/s": "injection_speed_mm_s",
    "Presion_soplado_psi": "blowing_pressure_psi",
    "Flujo_de_aire_soplado_l/min": "blowing_air_flow_l_min",
    "%Defectuosos": "defective_percentage",
}


def load_excel(path: str | Path, sheet_name: str = "nicky") -> pd.DataFrame:
    """Load the source workbook and retain its source row position."""
    raw = pd.read_excel(path, sheet_name=sheet_name)
    raw.columns = raw.columns.astype(str).str.strip()
    missing = sorted(set(SOURCE_COLUMN_MAP) - set(raw.columns))
    if missing:
        raise ValueError(f"Required source columns are missing: {missing}")
    frame = raw.rename(columns=SOURCE_COLUMN_MAP).copy()
    frame["original_row_index"] = np.arange(len(frame))
    return frame


def validate_feature_columns(columns: list[str] | tuple[str, ...]) -> None:
    """Reject outcome columns and any input set other than the reviewed allowlist."""
    selected = set(columns)
    forbidden = selected & FORBIDDEN_FEATURES
    if forbidden:
        raise ValueError(f"Outcome/leakage columns cannot be model inputs: {sorted(forbidden)}")
    if tuple(columns) != FEATURES:
        raise ValueError(f"Model inputs must match the reviewed feature set: {list(FEATURES)}")


def clean_and_build_target(frame: pd.DataFrame) -> tuple[pd.DataFrame, dict[str, int]]:
    """Apply the notebook's row-validity rules and construct rejection rate."""
    required = [DATE_COLUMN, REJECTED_COLUMN, PRODUCTION_COLUMN, *FEATURES]
    missing = sorted(set(required) - set(frame.columns))
    if missing:
        raise ValueError(f"Required modeling columns are missing: {missing}")
    validate_feature_columns(FEATURES)

    cleaned = frame.copy()
    cleaned[DATE_COLUMN] = pd.to_datetime(cleaned[DATE_COLUMN], errors="coerce")
    for column in [REJECTED_COLUMN, PRODUCTION_COLUMN, *NUMERICAL_FEATURES]:
        cleaned[column] = pd.to_numeric(cleaned[column], errors="coerce")

    checks = {
        "invalid_or_missing_date": cleaned[DATE_COLUMN].isna(),
        "duplicate_full_record": cleaned.duplicated(keep="first"),
        "missing_model_feature": cleaned[list(FEATURES)].isna().any(axis=1),
        "invalid_production_quantity": cleaned[PRODUCTION_COLUMN].isna()
        | cleaned[PRODUCTION_COLUMN].le(0),
        "invalid_rejected_quantity": cleaned[REJECTED_COLUMN].isna()
        | cleaned[REJECTED_COLUMN].lt(0),
        "rejected_exceeds_total": cleaned[REJECTED_COLUMN].gt(cleaned[PRODUCTION_COLUMN]),
    }
    invalid = (
        checks["invalid_or_missing_date"]
        | checks["missing_model_feature"]
        | checks["invalid_production_quantity"]
        | checks["invalid_rejected_quantity"]
        | checks["rejected_exceeds_total"]
    )
    valid = cleaned.loc[~invalid].copy()
    valid[TARGET_COLUMN] = valid[REJECTED_COLUMN] / valid[PRODUCTION_COLUMN] * 100
    # Stable chronological order preserves original order for ties on a date.
    valid = valid.sort_values([DATE_COLUMN, "original_row_index"], kind="stable").reset_index(drop=True)
    return valid, {name: int(mask.sum()) for name, mask in checks.items()} | {
        "excluded_invalid_rows": int(invalid.sum()),
        "valid_rows": int((~invalid).sum()),
    }


def temporal_split(frame: pd.DataFrame) -> pd.DataFrame:
    """Assign whole dates to ordered Train/Validation/Test periods.

    This preserves the existing cumulative row-share split and its date grouping.
    """
    if frame.empty:
        raise ValueError("Cannot split an empty dataset")
    ordered = frame.sort_values([DATE_COLUMN, "original_row_index"], kind="stable").copy()
    date_counts = ordered.groupby(DATE_COLUMN).size().sort_index()
    cumulative = date_counts.cumsum() / date_counts.sum()
    train_dates = cumulative.index[cumulative <= SPLIT_FRACTIONS[0]]
    if len(train_dates) == 0:
        train_dates = cumulative.index[:1]
    remaining = cumulative.loc[cumulative.index > train_dates[-1]]
    validation_dates = remaining.index[
        (remaining - cumulative.loc[train_dates[-1]]) <= SPLIT_FRACTIONS[1]
    ]
    if len(validation_dates) == 0 and len(remaining):
        validation_dates = remaining.index[:1]
    train_end = train_dates[-1]
    validation_end = validation_dates[-1] if len(validation_dates) else train_end
    ordered["split"] = np.where(
        ordered[DATE_COLUMN] <= train_end,
        "Train",
        np.where(ordered[DATE_COLUMN] <= validation_end, "Validation", "Test"),
    )
    validate_split_integrity(ordered)
    return ordered


def validate_split_integrity(frame: pd.DataFrame) -> None:
    """Ensure all split periods exist, are disjoint by date, and are chronological."""
    expected = {"Train", "Validation", "Test"}
    if set(frame["split"].unique()) != expected:
        raise ValueError("Temporal split must contain Train, Validation, and Test")
    dates = {name: set(part[DATE_COLUMN].unique()) for name, part in frame.groupby("split")}
    if dates["Train"] & dates["Validation"] or dates["Train"] & dates["Test"] or dates["Validation"] & dates["Test"]:
        raise ValueError("A date appears in more than one split")
    ranges = {name: (part[DATE_COLUMN].min(), part[DATE_COLUMN].max()) for name, part in frame.groupby("split")}
    if not (ranges["Train"][1] < ranges["Validation"][0] <= ranges["Validation"][1] < ranges["Test"][0]):
        raise ValueError("Temporal splits are not strictly chronological")


def model_inputs(frame: pd.DataFrame) -> pd.DataFrame:
    """Return the reviewed features only, rejecting missing input columns."""
    validate_feature_columns(FEATURES)
    missing = sorted(set(FEATURES) - set(frame.columns))
    if missing:
        raise ValueError(f"Required model features are missing: {missing}")
    return frame.loc[:, list(FEATURES)].copy()
