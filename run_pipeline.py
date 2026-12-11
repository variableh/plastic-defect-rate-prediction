"""
Run the complete modeling pipeline with conservative features.
This script replicates the notebook logic but runs as a standalone script.
"""
import pandas as pd
import numpy as np
from pathlib import Path
from sklearn.model_selection import train_test_split
from sklearn.dummy import DummyRegressor
from sklearn.metrics import mean_absolute_error
from catboost import CatBoostRegressor
import pickle

# ============================================================
# LOAD AND PREPARE DATA
# ============================================================
file_path = Path("data") / "raw" / "modelo.xlsx"
df = pd.read_excel(file_path, sheet_name="nicky")

# Column name translations
column_translation = {
    "Fecha_registro": "record_date",
    "Maquina": "machine",
    "Turno": "shift",
    "Nombre_producto": "product_name",
    "Peso_producto_gramos": "product_weight_grams",
    "Produccion_requerida": "required_production",
    "Producto_rechazados": "rejected_products",
    "Produccion_total": "total_production",
    "Peso_prom_bruto": "average_gross_weight",
    "Consumo_PP_kilos": "pp_consumption_kg",
    "Consumo_pigmento_kilos": "pigment_consumption_kg",
    "Kilos_colada": "runner_weight_kg",
    "Kilos_defectuosos": "defective_weight_kg",
    "%Colada": "runner_percentage",
    "%Defectuosos": "defective_percentage",
    "%Reproceso": "reprocessing_percentage",
    "Cavidades_molde": "mold_cavities",
    "Presion_inyeccion_bares": "injection_pressure_bar",
    "Presion_retencion_bares": "holding_pressure_bar",
    "Temp_mat_fundido": "melt_temperature",
    "Temp_molde_centigrados": "mold_temperature_celsius",
    "Tiempo_ciclo": "cycle_time",
    "Tiempo_enfriamiento_inyeccion_seg": "injection_cooling_time_sec",
    "Tiempo_expulsion_inyeccion_seg": "injection_ejection_time_sec",
    "Tiempo_retencion_inyeccion_seg": "injection_holding_time_sec",
    "Tiempo_de_extrusion_del_parison_soplado": "parison_extrusion_time",
    "Tiempo_de_cierre_del_molde_soplado": "blow_mold_closing_time",
    "Tiempo_de_soplado": "blowing_time",
    "Tiempo_de_enfriamiento_soplado": "blow_cooling_time",
    "Tiempo_de_expulsion_soplado": "blow_ejection_time",
    "Velocidad_de_Inyección_mm/s": "injection_speed_mm_s",
    "Presion_soplado_psi": "blowing_pressure_psi",
    "Flujo_de_aire_soplado_l/min": "blowing_air_flow_l_min"
}

df.columns = df.columns.str.strip()
df.rename(columns=column_translation, inplace=True)
df["record_date"] = pd.to_datetime(df["record_date"])

# Target variable
df["rejection_rate"] = (df["rejected_products"] / df["total_production"]) * 100

# ============================================================
# FEATURE GROUPS
# ============================================================
CONSERVATIVE_FEATURES = [
    "machine", "shift", "product_name", "product_weight_grams",
    "required_production", "mold_cavities"
]

PROCESS_PARAM_FEATURES = [
    "injection_pressure_bar", "holding_pressure_bar", "melt_temperature",
    "mold_temperature_celsius", "injection_speed_mm_s",
    "blowing_pressure_psi", "blowing_air_flow_l_min"
]

TIMING_FEATURES = [
    "cycle_time", "injection_cooling_time_sec", "injection_ejection_time_sec",
    "injection_holding_time_sec", "parison_extrusion_time",
    "blow_mold_closing_time", "blowing_time", "blow_cooling_time",
    "blow_ejection_time"
]

MODEL_A_FEATURES = CONSERVATIVE_FEATURES + PROCESS_PARAM_FEATURES
MODEL_B_FEATURES = CONSERVATIVE_FEATURES + TIMING_FEATURES

FEATURE_GROUPS = {
    "Conservative": CONSERVATIVE_FEATURES,
    "Model_A_ProcessParams": MODEL_A_FEATURES,
    "Model_B_TimingParams": MODEL_B_FEATURES,
}

CATEGORICAL_FEATURES = ["machine", "shift", "product_name"]
TARGET = "rejection_rate"
DATE_COL = "record_date"

# ============================================================
# CREATE MODELING DATASET
# ============================================================
all_candidate_features = CONSERVATIVE_FEATURES + PROCESS_PARAM_FEATURES + TIMING_FEATURES
model_df = df[[DATE_COL] + all_candidate_features + [TARGET]].copy()

# Clean and sort
model_df_clean = model_df.copy()
model_df_clean.columns = model_df_clean.columns.str.strip()
model_df_clean = model_df_clean.sort_values(by=DATE_COL).reset_index(drop=True)

print("Dataset shape:", model_df_clean.shape)
print("Missing values:", model_df_clean.isnull().sum().sum())
print("Date range:", model_df_clean[DATE_COL].min(), "to", model_df_clean[DATE_COL].max())

# ============================================================
# CHRONOLOGICAL SPLIT
# ============================================================
dates = sorted(model_df_clean[DATE_COL].unique())
train_dates, remaining_dates = train_test_split(dates, test_size=0.30, shuffle=False)
val_dates, test_dates = train_test_split(remaining_dates, test_size=0.50, shuffle=False)

train_df = model_df_clean[model_df_clean[DATE_COL].isin(train_dates)].copy()
val_df = model_df_clean[model_df_clean[DATE_COL].isin(val_dates)].copy()
test_df = model_df_clean[model_df_clean[DATE_COL].isin(test_dates)].copy()

print(f"\nTrain: {len(train_df)} orders, {train_df[DATE_COL].nunique()} dates")
print(f"Val: {len(val_df)} orders, {val_df[DATE_COL].nunique()} dates")
print(f"Test: {len(test_df)} orders, {test_df[DATE_COL].nunique()} dates")

# ============================================================
# HELPER FUNCTIONS
# ============================================================
def prepare_features(df, feature_list):
    X = df[feature_list].copy()
    for col in CATEGORICAL_FEATURES:
        if col in X.columns:
            X[col] = X[col].astype(str)
    return X

def train_baseline(X_train, y_train, X_val, y_val):
    model = DummyRegressor(strategy="mean")
    model.fit(X_train, y_train)
    preds = model.predict(X_val)
    return mean_absolute_error(y_val, preds), model

def train_global_catboost(X_train, y_train, X_val, y_val, categorical_features):
    cat_features = [c for c in categorical_features if c in X_train.columns]
    model = CatBoostRegressor(
        iterations=2000, learning_rate=0.05, depth=6,
        loss_function="MAE", eval_metric="MAE", random_seed=42,
        verbose=False, early_stopping_rounds=100
    )
    model.fit(X_train, y_train, cat_features=cat_features, eval_set=(X_val, y_val), verbose=False)
    preds = model.predict(X_val)
    return mean_absolute_error(y_val, preds), model

def train_separate_catboost(train_df, val_df, feature_list, categorical_features):
    cat_features = [c for c in categorical_features if c in feature_list]
    
    train_inj = train_df[train_df["machine"].astype(str).str.startswith("I")].copy()
    train_blow = train_df[train_df["machine"].astype(str).str.startswith("S")].copy()
    val_inj = val_df[val_df["machine"].astype(str).str.startswith("I")].copy()
    val_blow = val_df[val_df["machine"].astype(str).str.startswith("S")].copy()
    
    if len(train_inj) == 0 or len(val_inj) == 0 or len(train_blow) == 0 or len(val_blow) == 0:
        return None, None, None
    
    X_train_inj = prepare_features(train_inj, feature_list)
    y_train_inj = train_inj[TARGET]
    X_val_inj = prepare_features(val_inj, feature_list)
    y_val_inj = val_inj[TARGET]
    
    X_train_blow = prepare_features(train_blow, feature_list)
    y_train_blow = train_blow[TARGET]
    X_val_blow = prepare_features(val_blow, feature_list)
    y_val_blow = val_blow[TARGET]
    
    # Injection model
    model_inj = CatBoostRegressor(
        iterations=2000, learning_rate=0.05, depth=6,
        loss_function="MAE", eval_metric="MAE", random_seed=42,
        verbose=False, early_stopping_rounds=100
    )
    model_inj.fit(X_train_inj, y_train_inj, cat_features=cat_features, eval_set=(X_val_inj, y_val_inj), verbose=False)
    
    # Blow model
    model_blow = CatBoostRegressor(
        iterations=2000, learning_rate=0.05, depth=6,
        loss_function="MAE", eval_metric="MAE", random_seed=42,
        verbose=False, early_stopping_rounds=100
    )
    model_blow.fit(X_train_blow, y_train_blow, cat_features=cat_features, eval_set=(X_val_blow, y_val_blow), verbose=False)
    
    # Combine predictions
    preds_inj = model_inj.predict(X_val_inj)
    preds_blow = model_blow.predict(X_val_blow)
    
    combined_preds = pd.Series(index=val_df.index, dtype=float)
    combined_preds.loc[val_inj.index] = preds_inj
    combined_preds.loc[val_blow.index] = preds_blow
    
    val_mae = mean_absolute_error(val_df[TARGET], combined_preds)
    return val_mae, model_inj, model_blow

# ============================================================
# RUN EXPERIMENTS
# ============================================================
results = []
models = {}

for group_name, feature_list in FEATURE_GROUPS.items():
    print(f"\n{'='*60}")
    print(f"FEATURE GROUP: {group_name} ({len(feature_list)} features)")
    print(f"{'='*60}")
    
    X_train = prepare_features(train_df, feature_list)
    y_train = train_df[TARGET]
    X_val = prepare_features(val_df, feature_list)
    y_val = val_df[TARGET]
    
    # 1. Baseline
    baseline_mae, baseline_model = train_baseline(X_train, y_train, X_val, y_val)
    print(f"Baseline Val MAE: {baseline_mae:.4f}")
    
    # 2. Global CatBoost
    global_mae, global_model = train_global_catboost(X_train, y_train, X_val, y_val, CATEGORICAL_FEATURES)
    print(f"Global CatBoost Val MAE: {global_mae:.4f} (iterations: {global_model.best_iteration_})")
    
    # 3. Separate CatBoost
    separate_result = train_separate_catboost(train_df, val_df, feature_list, CATEGORICAL_FEATURES)
    if separate_result[0] is not None:
        separate_mae, model_inj, model_blow = separate_result
        print(f"Separate CatBoost Val MAE: {separate_mae:.4f} (Inj iter: {model_inj.best_iteration_}, Blow iter: {model_blow.best_iteration_})")
    else:
        separate_mae, model_inj, model_blow = None, None, None
        print("Separate CatBoost: Insufficient data")
    
    results.append({
        "Feature_Group": group_name,
        "Num_Features": len(feature_list),
        "Baseline_MAE": baseline_mae,
        "Global_CatBoost_MAE": global_mae,
        "Global_CatBoost_Iter": global_model.best_iteration_,
        "Separate_CatBoost_MAE": separate_mae,
        "Inj_Iter": model_inj.best_iteration_ if model_inj else None,
        "Blow_Iter": model_blow.best_iteration_ if model_blow else None,
    })
    
    models[group_name] = {
        "baseline": baseline_model,
        "global": global_model,
        "injection": model_inj,
        "blow": model_blow,
    }

results_df = pd.DataFrame(results)
print("\n" + "="*80)
print("VALIDATION MAE COMPARISON")
print("="*80)
print(results_df.round(4).to_string())

# ============================================================
# SELECT BEST ARCHITECTURE
# ============================================================
best_arch = {}
for _, row in results_df.iterrows():
    group = row["Feature_Group"]
    maes = {
        "Baseline": row["Baseline_MAE"],
        "Global_CatBoost": row["Global_CatBoost_MAE"],
        "Separate_CatBoost": row["Separate_CatBoost_MAE"] if row["Separate_CatBoost_MAE"] is not None else float('inf')
    }
    best = min(maes, key=maes.get)
    best_arch[group] = best
    print(f"{group}: Best = {best} (MAE: {maes[best]:.4f})")

# ============================================================
# RETRAIN ON TRAIN + VALIDATION
# ============================================================
train_val_df = pd.concat([train_df, val_df], axis=0).sort_values(DATE_COL).reset_index(drop=True)

final_models = {}
test_results = []

for group_name, feature_list in FEATURE_GROUPS.items():
    best = best_arch[group_name]
    print(f"\n{'='*60}")
    print(f"FINAL TRAINING: {group_name} -> {best}")
    print(f"{'='*60}")
    
    X_train_val = prepare_features(train_val_df, feature_list)
    y_train_val = train_val_df[TARGET]
    X_test_group = prepare_features(test_df, feature_list)
    y_test = test_df[TARGET]
    
    cat_features = [c for c in CATEGORICAL_FEATURES if c in feature_list]
    
    if best == "Baseline":
        model = DummyRegressor(strategy="mean")
        model.fit(X_train_val, y_train_val)
        test_preds = model.predict(X_test_group)
        test_mae = mean_absolute_error(y_test, test_preds)
        
    elif best == "Global_CatBoost":
        best_iter = models[group_name]["global"].best_iteration_
        model = CatBoostRegressor(
            iterations=best_iter + 1, learning_rate=0.05, depth=6,
            loss_function="MAE", eval_metric="MAE", random_seed=42, verbose=False
        )
        model.fit(X_train_val, y_train_val, cat_features=cat_features)
        test_preds = model.predict(X_test_group)
        test_mae = mean_absolute_error(y_test, test_preds)
        
    elif best == "Separate_CatBoost":
        train_val_inj = train_val_df[train_val_df["machine"].astype(str).str.startswith("I")].copy()
        train_val_blow = train_val_df[train_val_df["machine"].astype(str).str.startswith("S")].copy()
        test_inj = test_df[test_df["machine"].astype(str).str.startswith("I")].copy()
        test_blow = test_df[test_df["machine"].astype(str).str.startswith("S")].copy()
        
        X_tv_inj = prepare_features(train_val_inj, feature_list)
        y_tv_inj = train_val_inj[TARGET]
        X_tv_blow = prepare_features(train_val_blow, feature_list)
        y_tv_blow = train_val_blow[TARGET]
        X_te_inj = prepare_features(test_inj, feature_list)
        X_te_blow = prepare_features(test_blow, feature_list)
        
        inj_iter = models[group_name]["injection"].best_iteration_
        blow_iter = models[group_name]["blow"].best_iteration_
        
        model_inj = CatBoostRegressor(
            iterations=inj_iter + 1, learning_rate=0.05, depth=6,
            loss_function="MAE", eval_metric="MAE", random_seed=42, verbose=False
        )
        model_blow = CatBoostRegressor(
            iterations=blow_iter + 1, learning_rate=0.05, depth=6,
            loss_function="MAE", eval_metric="MAE", random_seed=42, verbose=False
        )
        
        model_inj.fit(X_tv_inj, y_tv_inj, cat_features=cat_features)
        model_blow.fit(X_tv_blow, y_tv_blow, cat_features=cat_features)
        
        test_preds = pd.Series(index=test_df.index, dtype=float)
        test_preds.loc[test_inj.index] = model_inj.predict(X_te_inj)
        test_preds.loc[test_blow.index] = model_blow.predict(X_te_blow)
        test_mae = mean_absolute_error(y_test, test_preds)
        model = {"injection": model_inj, "blow": model_blow}
    
    final_models[group_name] = model
    
    # Per-process test MAE
    test_inj_mask = test_df["machine"].astype(str).str.startswith("I")
    test_blow_mask = test_df["machine"].astype(str).str.startswith("S")
    
    inj_mae = mean_absolute_error(y_test[test_inj_mask], test_preds[test_inj_mask]) if test_inj_mask.any() else None
    blow_mae = mean_absolute_error(y_test[test_blow_mask], test_preds[test_blow_mask]) if test_blow_mask.any() else None
    
    test_results.append({
        "Feature_Group": group_name,
        "Architecture": best,
        "Test_MAE_Overall": test_mae,
        "Test_MAE_Injection": inj_mae,
        "Test_MAE_Blow": blow_mae,
    })
    
    print(f"Test MAE (Overall): {test_mae:.4f}")
    if inj_mae: print(f"Test MAE (Injection): {inj_mae:.4f}")
    if blow_mae: print(f"Test MAE (Blow): {blow_mae:.4f}")

test_results_df = pd.DataFrame(test_results)
print("\n" + "="*80)
print("TEST SET RESULTS")
print("="*80)
print(test_results_df.round(4).to_string())

# ============================================================
# ERROR ANALYSIS & PREDICTIONS EXPORT
# ============================================================
best_overall = test_results_df.loc[test_results_df["Test_MAE_Overall"].idxmin()]
best_group = best_overall["Feature_Group"]
best_arch = best_overall["Architecture"]

print(f"\nBest overall: {best_group} with {best_arch}")
print(f"Test MAE: {best_overall['Test_MAE_Overall']:.4f}")

best_feature_list = FEATURE_GROUPS[best_group]
X_test_best = prepare_features(test_df, best_feature_list)

if best_arch == "Baseline":
    best_model = final_models[best_group]
    test_predictions = best_model.predict(X_test_best)
elif best_arch == "Global_CatBoost":
    best_model = final_models[best_group]
    test_predictions = best_model.predict(X_test_best)
else:
    models_dict = final_models[best_group]
    test_inj = test_df[test_df["machine"].astype(str).str.startswith("I")].copy()
    test_blow = test_df[test_df["machine"].astype(str).str.startswith("S")].copy()
    X_te_inj = prepare_features(test_inj, best_feature_list)
    X_te_blow = prepare_features(test_blow, best_feature_list)
    test_predictions = pd.Series(index=test_df.index, dtype=float)
    test_predictions.loc[test_inj.index] = models_dict["injection"].predict(X_te_inj)
    test_predictions.loc[test_blow.index] = models_dict["blow"].predict(X_te_blow)

# Create predictions dataframe
pred_df = test_df[[DATE_COL, "machine", "shift", "product_name", TARGET]].copy()
pred_df["predicted_rejection_rate"] = test_predictions.values
pred_df["absolute_error"] = (pred_df[TARGET] - pred_df["predicted_rejection_rate"]).abs()
pred_df = pred_df.rename(columns={TARGET: "actual_rejection_rate"})

# Export to CSV
output_cols = ["record_date", "machine", "shift", "product_name",
               "actual_rejection_rate", "predicted_rejection_rate", "absolute_error"]
pred_df[output_cols].to_csv("test_predictions.csv", index=False)
print(f"\ntest_predictions.csv saved with shape: {pred_df.shape}")

# Top 10 errors
top10_errors = pred_df.nlargest(10, "absolute_error")[
    ["record_date", "machine", "shift", "product_name",
     "actual_rejection_rate", "predicted_rejection_rate", "absolute_error"]
].copy()
top10_errors["actual_rejection_rate"] = top10_errors["actual_rejection_rate"].round(4)
top10_errors["predicted_rejection_rate"] = top10_errors["predicted_rejection_rate"].round(4)
top10_errors["absolute_error"] = top10_errors["absolute_error"].round(4)

print("\nTop 10 Highest Absolute Error Orders:")
print(top10_errors.to_string())

# Error pattern analysis
print("\n" + "="*60)
print("ERROR PATTERN ANALYSIS")
print("="*60)

print(f"\nOverall Test MAE: {pred_df['absolute_error'].mean():.4f}")
print(f"Median Absolute Error: {pred_df['absolute_error'].median():.4f}")
print(f"Max Absolute Error: {pred_df['absolute_error'].max():.4f}")
print(f"Std of Errors: {pred_df['absolute_error'].std():.4f}")

pred_df["process"] = pred_df["machine"].astype(str).str[0].map({"I": "Injection", "S": "Blow"})
print("\nError by Process:")
process_errors = pred_df.groupby("process")["absolute_error"].agg(["mean", "median", "std", "max", "count"]).round(4)
print(process_errors.to_string())

print("\nError by Machine (top 5 worst):")
machine_errors = pred_df.groupby("machine")["absolute_error"].agg(["mean", "median", "count"]).round(4)
machine_errors = machine_errors.sort_values("mean", ascending=False).head(5)
print(machine_errors.to_string())

print("\nError by Product (min 3 orders, top 5 worst):")
product_errors = pred_df.groupby("product_name")["absolute_error"].agg(["mean", "median", "count"]).round(4)
product_errors = product_errors[product_errors["count"] >= 3].sort_values("mean", ascending=False).head(5)
print(product_errors.to_string())

print("\nError by Shift:")
shift_errors = pred_df.groupby("shift")["absolute_error"].agg(["mean", "median", "count"]).round(4)
print(shift_errors.to_string())

# High-error case inspection
print("\n" + "="*60)
print("HIGH-ERROR CASE INSPECTION")
print("="*60)

for idx, row in top10_errors.iterrows():
    print(f"\nOrder: {row['record_date'].date()} | {row['machine']} | {row['shift']} | {row['product_name'][:50]}")
    print(f"  Actual: {row['actual_rejection_rate']:.2f}% | Predicted: {row['predicted_rejection_rate']:.2f}% | Error: {row['absolute_error']:.2f}%")
    order_data = test_df.loc[idx]
    key_features = [c for c in best_feature_list if c in order_data.index]
    for feat in key_features:
        val = order_data[feat]
        if pd.notna(val):
            print(f"  {feat}: {val}")

# Save
top10_errors.to_csv("top10_errors.csv", index=False)
with open("final_models.pkl", "wb") as f:
    pickle.dump(final_models, f)
with open("test_results.pkl", "wb") as f:
    pickle.dump(test_results_df, f)
with open("val_results.pkl", "wb") as f:
    pickle.dump(results_df, f)

print("\nAll outputs saved:")
print("  - test_predictions.csv")
print("  - top10_errors.csv")
print("  - final_models.pkl")
print("  - test_results.pkl")
print("  - val_results.pkl")