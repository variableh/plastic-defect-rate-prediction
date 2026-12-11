"""Shared paths and modeling configuration."""

from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]
DATA_PATH = PROJECT_ROOT / "data" / "raw" / "modelo.xlsx"
OUTPUT_DIR = PROJECT_ROOT / "outputs"
MODEL_DIR = OUTPUT_DIR / "models"
PREDICTION_DIR = OUTPUT_DIR / "predictions"

TARGET_COLUMN = "rejection_rate"
REJECTED_COLUMN = "rejected_products"
PRODUCTION_COLUMN = "total_production"
DATE_COLUMN = "record_date"
TARGET_DEFINITION = "(Producto_rechazados / Produccion_total) * 100"

NUMERICAL_FEATURES = (
    "injection_pressure_bar",
    "holding_pressure_bar",
    "melt_temperature",
    "mold_temperature_celsius",
    "injection_speed_mm_s",
    "blowing_pressure_psi",
    "blowing_air_flow_l_min",
)
CATEGORICAL_FEATURES = ("machine", "shift", "product_name")
FEATURES = NUMERICAL_FEATURES + CATEGORICAL_FEATURES
FORBIDDEN_FEATURES = frozenset(
    {REJECTED_COLUMN, PRODUCTION_COLUMN, TARGET_COLUMN, "defective_percentage"}
)

RANDOM_SEED = 42
PRACTICAL_IMPROVEMENT_THRESHOLD_PP = 0.01
SPLIT_FRACTIONS = (0.68, 0.16)
CATBOOST_CONFIG = {
    "iterations": 1500,
    "learning_rate": 0.05,
    "depth": 6,
    "loss_function": "MAE",
    "random_seed": RANDOM_SEED,
    "verbose": False,
    "allow_writing_files": False,
}
