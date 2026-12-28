# Birla Opus — Procurement Strategy Model

Interactive ML pipeline and sourcing strategy dashboard for Birla Opus's 20-SKU raw material portfolio.

**Live Dashboard:** https://gaurank-jain.github.io/Birla-Opus-Live-Project/

## Pipeline Overview

1. `01_generate_training_data.py` — Builds a quarterly SKU-level dataset (`training_data.csv`, 560 rows × 53 columns: 20 SKUs × 28 quarters) from commodity prices, USD/INR FX, container freight, India demand indicators, and supplier profiles in `birla_opus_data/`.
2. `02_train_model.py` — Trains a Random Forest strategy classifier (`Local` / `Global` / `Mix`) and 4 Gradient Boosting KPI regressors using 5-fold stratified cross-validation. Saves trained artifacts (`.pkl`) and evaluation metrics (`model_results.json`).
3. `03_generate_dashboard_output.py` — Runs inference on the latest quarter and produces portfolio summaries, health flags, and per-SKU recommendations in `dashboard_output.json`.

## Key Results (Q4 2026 Snapshot)

| Metric | Value |
| --- | --- |
| Total Annual Spend | ₹1,089.2 Cr |
| Potential Annual Savings | ₹3.23 Cr |
| Working Capital Unlocked | ₹36.79 Cr |
| Average OTD | 82.6% → 83.4% |
| Portfolio Health | 12 Optimal / 0 Watchlist / 8 Switch Needed |
| Strategy Split (Recommended) | Local: 14 · Mix: 5 · Global: 1 |

### Model Evaluation (5-Fold Stratified CV)

- **Strategy Classifier (`RandomForestClassifier`):** Accuracy `96.25% ± 2.13%` · Precision `96.68%` · Recall `96.25%` · F1 `96.36%`
- **KPI Regressors (`GradientBoostingRegressor`):**
  - Working Capital (₹ Lakhs): MAE `66.55`, R² `0.9396`
  - On-Time Delivery %: MAE `1.85`, R² `0.8267`
  - Lead Time (days): MAE `2.31`, R² `0.8144`
  - Savings %: MAE `0.05`, R² `0.6035`

## Running Locally

```bash
pip install -r requirements.txt
python 01_generate_training_data.py
python 02_train_model.py
python 03_generate_dashboard_output.py
```

On Windows PowerShell, set `$env:PYTHONUTF8 = "1"` before running so Unicode symbols in console output render cleanly.
