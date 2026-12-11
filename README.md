# Plastic Defect Rate Prediction

This repository evaluates whether production-order data can estimate the share of rejected plastic products. It compares a mean baseline with a global CatBoost regressor using a chronological holdout. The final model is selected on validation data only.

## Target and inputs

The target is `rejection_rate = (Producto_rechazados / Produccion_total) * 100`, measured in percentage points. The ten reviewed inputs are:

- Numerical: `injection_pressure_bar`, `holding_pressure_bar`, `melt_temperature`, `mold_temperature_celsius`, `injection_speed_mm_s`, `blowing_pressure_psi`, `blowing_air_flow_l_min`.
- Categorical: `machine`, `shift`, `product_name`.

Rejected counts, total production, rejection rate, and other outcome-derived fields are excluded from model inputs. The recording time and operational availability of the seven process parameters have not been independently verified; confirm them before interpreting this as a pre-quality-control prediction.

## Evaluation and results

Rows are sorted by date and complete dates stay together. Train, validation, and test contain 4,300 (2023-06-13–2023-10-29), 1,001 (2023-10-30–2023-11-26), and 1,056 (2023-11-27–2023-12-30) orders, respectively. Validation selects the model; test is used once for final evaluation.

| Model | Validation MAE (pp) | Test MAE (pp) |
|---|---:|---:|
| Mean Baseline (current run) | 0.685891 | 0.703767 |
| Global CatBoost (current run) | 0.685857 | 0.703967 |

CatBoost's validation improvement is below the pre-set 0.01 percentage-point practical threshold, so the simpler mean baseline is selected. It predicts about 5.2128% for every order and cannot distinguish higher-risk from lower-risk orders. The original documented reference CatBoost values were 0.685879 pp Validation and 0.703640 pp Test; the latest run differs slightly, while baseline values match. The pipeline recalculates results from the workbook.

## Setup and use

Python 3.11 or newer is required by the pinned NumPy version. The training run that produced the current artifacts used Python 3.13.5.

```bash
python -m venv .venv
# Windows: .venv\Scripts\activate
# macOS/Linux: source .venv/bin/activate
python -m pip install -r requirements.txt
python main.py train
pytest
```

The direct dependency pins are the versions observed in the verified training environment. The training metadata records the installed package versions at runtime.

Training reads `data/raw/modelo.xlsx` (sheet `nicky`), performs the temporal experiment, and writes model artifacts and evaluation CSVs under `outputs/`. To predict new orders, provide a CSV with exactly the ten model features; no outcome columns are needed:

```bash
python main.py predict --input path/to/new_orders.csv --output outputs/predictions/new_predictions.csv
```

The prediction command appends `predicted_rejection_rate`. It uses the selected artifact recorded in `outputs/model_metadata.json`.

## Repository map

```text
data/raw/                  Source workbook
notebooks/exploratory_analysis.ipynb  Reproducible analysis notebook
src/plastic_defect/        Configuration, data, modeling, prediction modules
tests/                     Data, temporal, modeling, prediction tests
outputs/models/            Selected model and CatBoost comparison candidate
outputs/predictions/       Test predictions, comparison, top-error sample
reports/                   Space for generated review materials
main.py                    Training and prediction CLI
report.md                  Technical report
reports/audit_summary.md   Initial repository audit and verification summary
reports/final_project_report_fa.md  Comprehensive Persian project report
```

## Limitations

The selected baseline estimates only the global average; it is not an order-level risk ranking model. The date range covers roughly six months, process-feature timing is unverified, and previously documented process-specific experiments are historical rather than comparable to the final controlled split. The repository tracks the source workbook, but available project materials do not establish redistribution permission. Confirm its publication rights before distributing the repository.
