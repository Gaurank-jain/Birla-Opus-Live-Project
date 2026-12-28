"""
STEP 2: Train Procurement Strategy Classifier + KPI Regressors.

- Random Forest Classifier for optimal strategy (Local/Global/Mix)
- Gradient Boosting Regressors for each KPI (OTD, lead time, working capital, savings)
- 5-fold stratified cross-validation
- Reports accuracy, precision, recall, F1-score
"""

import pandas as pd
import numpy as np
import json
import os
import warnings
warnings.filterwarnings('ignore')

from sklearn.ensemble import RandomForestClassifier, GradientBoostingRegressor, GradientBoostingClassifier
from sklearn.model_selection import StratifiedKFold, cross_val_predict
from sklearn.preprocessing import LabelEncoder
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    classification_report, confusion_matrix, mean_absolute_error, r2_score
)

OUT_DIR = os.path.dirname(os.path.abspath(__file__))
df = pd.read_csv(f"{OUT_DIR}/training_data.csv")

print(f"Dataset: {len(df)} rows × {len(df.columns)} columns")
print(f"Strategy distribution:\n{df['optimal_strategy'].value_counts()}\n")

# ============================================================
# 1. DEFINE FEATURES & TARGETS
# ============================================================
feature_cols = [
    "annual_volume_tons", "import_share_pct",
    "n_domestic_suppliers", "n_imported_suppliers", "is_backward_integrated",
    "usd_inr_rate", "container_freight_rate", "commodity_price_usd",
    "price_volatility_6m", "cement_demand_index", "paint_demand_index",
    "avg_quality_domestic", "avg_quality_imported",
    "avg_otif_domestic", "avg_otif_imported",
    "avg_lead_domestic_days", "avg_lead_imported_days",
    "avg_geopolitical_risk", "avg_esg_score",
    "supplier_conc_domestic", "supplier_conc_imported",
    "cost_dom_mult", "cost_imp_mult", "quality_weight",
    "domestic_landed_cost_inr", "imported_landed_cost_inr", "mix_landed_cost_inr",
    "risk_local", "risk_global", "risk_mix",
]

X = df[feature_cols].copy()
y_strategy = df["optimal_strategy"].copy()

# KPI targets (for the OPTIMAL strategy)
kpi_cols = {
    "otd": {"Local": "otd_local_pct", "Global": "otd_global_pct", "Mix": "otd_mix_pct"},
    "lead_time": {"Local": "lead_time_local_days", "Global": "lead_time_global_days", "Mix": "lead_time_mix_days"},
    "working_capital": {"Local": "wc_local_lakhs", "Global": "wc_global_lakhs", "Mix": "wc_mix_lakhs"},
    "savings_pct": "savings_pct",
}

# Create target KPI columns based on optimal strategy
for kpi_name, col_map in kpi_cols.items():
    if isinstance(col_map, dict):
        df[f"target_{kpi_name}"] = df.apply(
            lambda r: r[col_map[r["optimal_strategy"]]], axis=1
        )
    else:
        df[f"target_{kpi_name}"] = df[col_map]

# Encode strategy labels
le = LabelEncoder()
y_encoded = le.fit_transform(y_strategy)
class_names = le.classes_
print(f"Classes: {list(class_names)} → {list(range(len(class_names)))}\n")

# ============================================================
# 2. STRATEGY CLASSIFIER — 5-Fold Stratified CV
# ============================================================
print("=" * 60)
print("STRATEGY CLASSIFIER (Random Forest) — 5-Fold Stratified CV")
print("=" * 60)

skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)

clf = RandomForestClassifier(
    n_estimators=200,
    max_depth=12,
    min_samples_split=5,
    min_samples_leaf=2,
    class_weight="balanced",  # handles class imbalance
    random_state=42,
    n_jobs=-1,
)

# Cross-validated predictions
y_pred_cv = cross_val_predict(clf, X, y_encoded, cv=skf, method='predict')

# Fold-level metrics
print("\n--- Fold-Level Results ---")
fold_metrics = []
for fold_i, (train_idx, test_idx) in enumerate(skf.split(X, y_encoded)):
    X_tr, X_te = X.iloc[train_idx], X.iloc[test_idx]
    y_tr, y_te = y_encoded[train_idx], y_encoded[test_idx]

    clf_fold = RandomForestClassifier(
        n_estimators=200, max_depth=12, min_samples_split=5,
        min_samples_leaf=2, class_weight="balanced", random_state=42, n_jobs=-1
    )
    clf_fold.fit(X_tr, y_tr)
    y_pred_fold = clf_fold.predict(X_te)

    acc = accuracy_score(y_te, y_pred_fold)
    prec = precision_score(y_te, y_pred_fold, average='weighted', zero_division=0)
    rec = recall_score(y_te, y_pred_fold, average='weighted', zero_division=0)
    f1 = f1_score(y_te, y_pred_fold, average='weighted', zero_division=0)

    fold_metrics.append({"fold": fold_i + 1, "accuracy": acc, "precision": prec, "recall": rec, "f1": f1})
    print(f"  Fold {fold_i+1}: Accuracy={acc:.4f}  Precision={prec:.4f}  Recall={rec:.4f}  F1={f1:.4f}")

fold_df = pd.DataFrame(fold_metrics)
print(f"\n  Mean:   Accuracy={fold_df['accuracy'].mean():.4f}  Precision={fold_df['precision'].mean():.4f}  "
      f"Recall={fold_df['recall'].mean():.4f}  F1={fold_df['f1'].mean():.4f}")
print(f"  Std:    Accuracy={fold_df['accuracy'].std():.4f}  Precision={fold_df['precision'].std():.4f}  "
      f"Recall={fold_df['recall'].std():.4f}  F1={fold_df['f1'].std():.4f}")

# Overall CV classification report
print("\n--- Overall CV Classification Report ---")
print(classification_report(y_encoded, y_pred_cv, target_names=class_names, digits=4, zero_division=0))

# Confusion Matrix
cm = confusion_matrix(y_encoded, y_pred_cv, labels=range(len(class_names)))
print("--- Confusion Matrix ---")
print(f"{'':12s}", end="")
for cn in class_names:
    print(f"{cn:>8s}", end="")
print()
for i, cn in enumerate(class_names):
    print(f"{cn:12s}", end="")
    for j in range(len(class_names)):
        print(f"{cm[i][j]:8d}", end="")
    print()

# ============================================================
# 3. TRAIN FINAL CLASSIFIER (all data) for feature importance
# ============================================================
clf.fit(X, y_encoded)
importances = pd.Series(clf.feature_importances_, index=feature_cols).sort_values(ascending=False)
print("\n--- Top 15 Feature Importances ---")
for feat, imp in importances.head(15).items():
    print(f"  {feat:35s} {imp:.4f}")

# ============================================================
# 4. KPI REGRESSORS — 5-Fold CV
# ============================================================
print("\n" + "=" * 60)
print("KPI REGRESSORS (Gradient Boosting) — 5-Fold CV")
print("=" * 60)

kpi_targets = ["target_otd", "target_lead_time", "target_working_capital", "target_savings_pct"]
kpi_names = ["On-Time Delivery %", "Lead Time (days)", "Working Capital (₹ Lakhs)", "Savings %"]

kpi_results = {}
kpi_models = {}

for kpi_col, kpi_name in zip(kpi_targets, kpi_names):
    y_kpi = df[kpi_col].values

    reg = GradientBoostingRegressor(
        n_estimators=150, max_depth=5, learning_rate=0.1,
        min_samples_split=5, random_state=42
    )

    kf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    # Use strategy as stratification for regressors too
    y_pred_kpi = cross_val_predict(reg, X, y_kpi, cv=kf.split(X, y_encoded))

    mae = mean_absolute_error(y_kpi, y_pred_kpi)
    r2 = r2_score(y_kpi, y_pred_kpi)

    kpi_results[kpi_name] = {"MAE": mae, "R²": r2}
    print(f"\n  {kpi_name}:")
    print(f"    MAE = {mae:.4f}   R² = {r2:.4f}")

    # Train final model
    reg.fit(X, y_kpi)
    kpi_models[kpi_col] = reg

# ============================================================
# 5. SAVE MODEL ARTIFACTS
# ============================================================
import joblib

# Save classifier
joblib.dump(clf, f"{OUT_DIR}/strategy_classifier.pkl")
joblib.dump(le, f"{OUT_DIR}/label_encoder.pkl")

# Save KPI regressors
for kpi_col, model in kpi_models.items():
    joblib.dump(model, f"{OUT_DIR}/regressor_{kpi_col}.pkl")

# Save results summary
results_summary = {
    "classifier": {
        "model": "RandomForestClassifier",
        "n_estimators": 200,
        "cv_folds": 5,
        "class_weights": "balanced",
        "mean_accuracy": float(fold_df['accuracy'].mean()),
        "std_accuracy": float(fold_df['accuracy'].std()),
        "mean_precision": float(fold_df['precision'].mean()),
        "std_precision": float(fold_df['precision'].std()),
        "mean_recall": float(fold_df['recall'].mean()),
        "std_recall": float(fold_df['recall'].std()),
        "mean_f1": float(fold_df['f1'].mean()),
        "std_f1": float(fold_df['f1'].std()),
        "fold_results": fold_metrics,
        "confusion_matrix": cm.tolist(),
        "class_names": list(class_names),
        "top_features": {k: float(v) for k, v in importances.head(15).items()},
    },
    "kpi_regressors": {
        kpi_name: {"MAE": float(v["MAE"]), "R²": float(v["R²"])}
        for kpi_name, v in kpi_results.items()
    },
}

with open(f"{OUT_DIR}/model_results.json", "w") as f:
    json.dump(results_summary, f, indent=2)

print(f"\n{'='*60}")
print("Models saved:")
print(f"  strategy_classifier.pkl")
print(f"  label_encoder.pkl")
print(f"  4 × regressor_*.pkl")
print(f"  model_results.json")
print(f"{'='*60}")

# Save feature list for inference
with open(f"{OUT_DIR}/feature_cols.json", "w") as f:
    json.dump(feature_cols, f)

print("\nDone!")
