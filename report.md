# Technical Report: Plastic Defect Rate Prediction

## Executive summary

This project estimates the rejection rate for a production order. The final controlled comparison uses a chronological Train/Validation/Test split and a fixed set of ten inputs. A `DummyRegressor(strategy="mean")` is selected because the global CatBoost model did not beat it by the pre-defined practical threshold of 0.01 percentage points on Validation. The selected baseline predicts approximately 5.2128% for every order; it does not distinguish individual order risk.

The documented reference MAEs are 0.685891 pp (Baseline) and 0.685879 pp (CatBoost) on Validation, and 0.703767 pp and 0.703640 pp, respectively, on Test. The pipeline recalculates these values rather than using them as constants.

## Data and cleaning

The source is `data/raw/modelo.xlsx`, sheet `nicky`. It contains 6,357 rows and 33 columns in the reviewed workbook. Spanish source columns are mapped to readable internal names. The original workbook is not modified. The source row index is kept for joining exported test records back to the workbook.

Dates and numerical model fields are parsed explicitly. Rows are excluded when their date is invalid, any model input is missing, production quantity is missing or not positive, rejected quantity is missing or negative, or rejected quantity exceeds total production. Full-record duplicates are counted for review but are not automatically discarded. These choices preserve the existing notebook's cleaning behavior.

The target is calculated as:

```text
rejection_rate = (Producto_rechazados / Produccion_total) * 100
```

The value and MAE are in percentage points. The source's `%Defectuosos` is treated as outcome-derived and is not used as a feature.

## Inputs and leakage review

| Type | Features |
|---|---|
| Numerical | `injection_pressure_bar`, `holding_pressure_bar`, `melt_temperature`, `mold_temperature_celsius`, `injection_speed_mm_s`, `blowing_pressure_psi`, `blowing_air_flow_l_min` |
| Categorical | `machine`, `shift`, `product_name` |

The model input is an explicit allowlist. Rejected count, production count, rejection rate, defective percentage, and other non-allowlisted columns cannot enter the feature frame. This prevents direct target leakage.

**Unverified assumption:** the workbook does not establish when the seven process parameters are recorded. Their availability before quality control must be confirmed with the production data owner. No claim is made that they are guaranteed to be available at the intended prediction point.

## Temporal evaluation

Records are sorted chronologically, with original row position providing a stable order for records on the same date. Dates are assigned as whole groups using the existing cumulative row-share rule (68% Train, next 16% Validation, remaining Test). The split is checked for date overlap and chronological ordering. No random split is used.

| Set | Orders | Date range | Role |
|---|---:|---|---|
| Train | 4,300 | 2023-06-13 to 2023-10-29 | Fit candidate models |
| Validation | 1,001 | 2023-10-30 to 2023-11-26 | CatBoost early stopping and model selection |
| Test | 1,056 | 2023-11-27 to 2023-12-30 | Final holdout evaluation |

Test is not used for feature selection, tuning, or selection. Both final refitted models are evaluated on Test to provide a transparent comparison, without changing the validation-based choice.

## Modeling and selection

The baseline is `DummyRegressor(strategy="mean")`. CatBoost is one global regressor using native categorical handling, MAE loss, 1,500 maximum iterations, learning rate 0.05, depth 6, random seed 42, and Validation early stopping with patience 100. The best Validation iteration is used when refitting CatBoost on Train + Validation. The baseline is also refit on Train + Validation.

| Model | Validation MAE (pp) | Test MAE (pp) |
|---|---:|---:|
| Mean Baseline (latest run) | 0.685891 | 0.703767 |
| Global CatBoost (latest run) | 0.685857 | 0.703967 |

The earlier documented reference values were 0.685879 pp / 0.703640 pp for CatBoost. The latest run gives 0.685857 pp / 0.703967 pp; the baseline metrics reproduce to the documented precision. CatBoost improves Validation by about 0.000034 pp in the latest run, still below the predeclared 0.01 pp threshold. The Mean Baseline is therefore selected for simplicity. Its refitted constant prediction is approximately 5.2128%. This result indicates that the experiment did not demonstrate useful order-level separation; it does not prove CatBoost is universally ineffective.

The small CatBoost difference is documented rather than suppressed. A manual run retaining source row order reproduced the former CatBoost metrics; the shared pipeline sorts chronologically with stable original-row ordering. The precise cause of the difference has not been isolated, so no causal claim is made. The installed CatBoost version is 1.2.10. The date partitions, inputs, selection threshold, and selected baseline are unchanged, and both old and current candidate results remain below the practical selection threshold.

## Test error analysis

Reference analysis for the selected baseline:

| Statistic | Absolute error (pp) |
|---|---:|
| MAE | 0.7038 |
| Median | 0.7184 |
| 90th percentile | 1.2580 |
| Maximum | 1.3666 |

There are 25 observations tied at the maximum absolute error. `top10_errors.csv` intentionally contains ten rows chosen from this tied group; it is not a list of ten uniquely worst orders. Residuals are defined as actual minus predicted. Because the baseline is constant, its error analysis describes overall under/overprediction but cannot identify useful order-specific risk factors or causes.

## Historical experiments (not the final evaluation)

Earlier notebook/report iterations evaluated separate Injection and Blow CatBoost models and broader feature sets. The earlier report recorded a validation MAE around 0.5798 pp and overall test MAE around 0.6164 pp (Injection 0.7183 pp; Blow 0.3361 pp), versus that iteration's baseline test MAE around 0.7063 pp. Those experiments used a different modeling setup and are retained as project history only. They are not comparable to, nor a replacement for, the final fixed-feature global comparison above. Broader inputs included variables such as polypropylene consumption and weight whose availability or relationship to outcomes needed further review.

## Reproducibility and artifacts

Run `python main.py train` from the repository root. The command reads the source workbook, validates and cleans it, creates temporal splits, performs Validation-only selection, refits on Train + Validation, and writes:

- `outputs/models/selected_baseline.joblib` (or selected CatBoost model if the validation rule selects it)
- `outputs/models/catboost_candidate.cbm`
- `outputs/model_metadata.json` with the selected model, input definition, split ranges, recalculated metrics, actual package versions, timestamp, and random seed
- `outputs/predictions/model_comparison.csv`
- `outputs/predictions/test_predictions.csv`
- `outputs/predictions/top10_errors.csv`

Use `python main.py predict --input orders.csv --output predictions.csv` with the ten feature columns only. The model produces a point estimate, not a calibrated probability or risk score. Tests use small synthetic data and do not depend on the workbook.

`requirements.txt` pins the direct dependencies to versions observed in the verified training environment; each training run records installed package versions in its metadata.

## Repository and publication notes

The source workbook is tracked in Git. The checked-in project materials do not specify whether the dataset may be redistributed. This is unresolved; confirm permission before public redistribution. No destructive Git operation or history rewrite was performed.

## Limitations and next steps

1. Confirm process-parameter recording times and intended prediction point.
2. Confirm dataset redistribution permission.
3. Investigate whether additional valid pre-decision signals or more history can support meaningful order-level prediction, keeping a future test period untouched.
4. Reassess performance on later production periods before operational use.

The current work is a reproducible retrospective evaluation, not a production-ready quality-control system.
