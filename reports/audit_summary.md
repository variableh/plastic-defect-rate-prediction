# Repository Audit Summary

## Starting architecture

- The tracked project consisted of one root-level analysis notebook, a README, a detailed report, the source Excel workbook, and exported model/prediction files.
- Data preparation, chronological splitting, model fitting, evaluation, error analysis, and export logic lived in notebook cells. There was no reusable Python package, CLI, automated test suite, dependency manifest, or CI workflow.
- Git history contains prior model iterations. The working tree also contained an untracked `project.rar`; it was left untouched.

## Existing ML pipeline

- The target was computed from rejected and total production counts as a percentage.
- The reviewed input set had seven numeric process parameters and three categorical fields. Outcome-derived fields were excluded.
- The notebook grouped whole dates into chronological Train, Validation, and Test sets. Baseline and global CatBoost were compared on Validation, with a 0.01 percentage-point improvement threshold; final models were evaluated on Test.
- The documentation reported Baseline MAEs of 0.685891 pp (Validation) and 0.703767 pp (Test), and CatBoost MAEs of 0.685879 pp and 0.703640 pp.

## Findings and risks

- Direct target leakage was prevented in the notebook by a fixed feature list, but no reusable feature-boundary check or new-order prediction interface existed.
- The seven process parameters' recording/availability times were not established. This remains a limitation; the refactor does not claim they are all available before quality control.
- The split and notebook logic needed to be made reusable and tested. The notebook also needed to call the shared implementation to prevent drift.
- The tracked workbook's redistribution permission is undocumented in the checked-in materials. It remains in place; confirm permission before public distribution.
- Historical process-specific experiments and tied maximum-error samples needed clear labels so they could not be mistaken for final results or uniquely ranked worst records.

## Changes made

- Added `src/plastic_defect/` for shared configuration, data validation/cleaning/splitting, modeling, artifact metadata, and prediction.
- Added `main.py`, `requirements.txt`, `tests/`, and a basic GitHub Actions workflow.
- Moved the analytical notebook to `notebooks/exploratory_analysis.ipynb` and refactored it to call the shared pipeline.
- Replaced the brief README with an English project guide and maintained a detailed technical report.
- Organized generated artifacts into `outputs/models/` and `outputs/predictions/`, with metadata at `outputs/model_metadata.json`.

## Verification and discrepancy

- The full training CLI ran on the checked-in workbook; 6,357 rows were valid, and the documented 4,300 / 1,001 / 1,056 split counts and date ranges matched.
- Baseline metrics and test error statistics reproduced exactly. Latest CatBoost metrics were 0.685857 pp Validation and 0.703967 pp Test, a small difference from the previous references. Validation selection remains Baseline because the difference is well below 0.01 pp. The exact cause of the CatBoost metric shift has not been isolated.
- Ten automated tests pass. A feature-only CSV prediction was exercised successfully.
