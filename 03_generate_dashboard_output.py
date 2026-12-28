"""
STEP 3: Generate dashboard-ready output matching the user's Sourcing Strategy dashboard.

Produces:
- Per-SKU strategy recommendation with health flags
- Portfolio summary: savings, working capital, OTD%, strategy split
- Risk flags
- KPI impact of recommended changes
"""

import pandas as pd
import numpy as np
import json
import joblib
import os

OUT_DIR = os.path.dirname(os.path.abspath(__file__))

# Load models
clf = joblib.load(f"{OUT_DIR}/strategy_classifier.pkl")
le = joblib.load(f"{OUT_DIR}/label_encoder.pkl")
reg_otd = joblib.load(f"{OUT_DIR}/regressor_target_otd.pkl")
reg_lt = joblib.load(f"{OUT_DIR}/regressor_target_lead_time.pkl")
reg_wc = joblib.load(f"{OUT_DIR}/regressor_target_working_capital.pkl")
reg_sav = joblib.load(f"{OUT_DIR}/regressor_target_savings_pct.pkl")

with open(f"{OUT_DIR}/feature_cols.json") as f:
    feature_cols = json.load(f)

# Load latest quarter data
df = pd.read_csv(f"{OUT_DIR}/training_data.csv")
latest_q = df["quarter"].max()
latest = df[df["quarter"] == latest_q].copy()

print(f"Dashboard output for: {latest_q}")
print(f"{'='*90}")

# ============================================================
# 1. MODEL PREDICTIONS on latest quarter
# ============================================================
X_latest = latest[feature_cols]
pred_encoded = clf.predict(X_latest)
pred_strategy = le.inverse_transform(pred_encoded)
pred_proba = clf.predict_proba(X_latest)

pred_otd = reg_otd.predict(X_latest)
pred_lt = reg_lt.predict(X_latest)
pred_wc = reg_wc.predict(X_latest)
pred_savings = reg_sav.predict(X_latest)

latest = latest.copy()
latest["model_recommended_strategy"] = pred_strategy
latest["model_confidence"] = [max(p) for p in pred_proba]
latest["predicted_otd_pct"] = pred_otd
latest["predicted_lead_time_days"] = pred_lt
latest["predicted_wc_lakhs"] = pred_wc
latest["predicted_savings_pct"] = pred_savings

# ============================================================
# 2. HEALTH FLAGS & RECOMMENDED MOVES
# ============================================================
def get_health_move(row):
    cs = row["current_strategy"]
    rec = row["model_recommended_strategy"]
    conf = row["model_confidence"]

    if cs == rec:
        return "Optimal", f"Stay {cs}" if cs != "Mix" else "Maintain Mix"
    elif conf < 0.55:
        return "Watchlist", "Review Terms"
    else:
        if rec == "Mix":
            return "Switch Needed", "Move to Mix (50/50)"
        elif rec == "Local":
            return "Switch Needed", "Switch to Local"
        elif rec == "Global":
            return "Switch Needed", "Switch to Global"
        else:
            return "Watchlist", "Review Terms"

latest[["model_health_flag", "model_recommended_move"]] = latest.apply(
    lambda r: pd.Series(get_health_move(r)), axis=1
)

# ============================================================
# 3. COMPUTE KPIs for current vs recommended strategy
# ============================================================
def get_kpi_for_strategy(row, strategy):
    if strategy == "Local":
        return row["otd_local_pct"], row["lead_time_local_days"], row["wc_local_lakhs"]
    elif strategy == "Global":
        return row["otd_global_pct"], row["lead_time_global_days"], row["wc_global_lakhs"]
    else:
        return row["otd_mix_pct"], row["lead_time_mix_days"], row["wc_mix_lakhs"]

for _, row in latest.iterrows():
    cur_otd, cur_lt, cur_wc = get_kpi_for_strategy(row, row["current_strategy"])
    rec_otd, rec_lt, rec_wc = get_kpi_for_strategy(row, row["model_recommended_strategy"])

# ============================================================
# 4. PORTFOLIO-LEVEL DASHBOARD SUMMARY
# ============================================================

# --- Strategy split ---
strat_counts = latest["model_recommended_strategy"].value_counts()
print("\n📊 PORTFOLIO STRATEGY SPLIT (Model Recommended)")
for s in ["Local", "Global", "Mix"]:
    cnt = strat_counts.get(s, 0)
    print(f"  {s:8s}: {cnt} SKUs")

# --- Health split ---
health_counts = latest["model_health_flag"].value_counts()
n_green = health_counts.get("Optimal", 0)
n_yellow = health_counts.get("Watchlist", 0)
n_red = health_counts.get("Switch Needed", 0)
print(f"\n🏥 PORTFOLIO HEALTH: {n_green}G / {n_yellow}Y / {n_red}R")

# --- Total potential savings ---
# Compute annual spend per SKU (approximate)
latest["annual_spend_cr"] = (
    latest["annual_volume_tons"] * latest["commodity_price_usd"] * latest["usd_inr_rate"]
) / 1e7  # convert to Cr

# Recompute savings based on model's recommendation vs current strategy
for idx, row in latest.iterrows():
    cost_map = {"Local": row["domestic_landed_cost_inr"], "Global": row["imported_landed_cost_inr"], "Mix": row["mix_landed_cost_inr"]}
    cur_cost = cost_map.get(row["current_strategy"], row["mix_landed_cost_inr"])
    rec_cost = cost_map.get(row["model_recommended_strategy"], row["mix_landed_cost_inr"])
    sav_pct = max(0, (cur_cost - rec_cost) / (cur_cost + 0.01) * 100)
    latest.at[idx, "savings_pct"] = sav_pct

latest["potential_savings_cr"] = latest["savings_pct"] / 100 * latest["annual_spend_cr"]

total_savings = latest["potential_savings_cr"].sum()
total_spend = latest["annual_spend_cr"].sum()
print(f"\n💰 TOTAL ANNUAL SPEND: ₹{total_spend:.1f} Cr")
print(f"💰 POTENTIAL ANNUAL SAVINGS: ₹{total_savings:.2f} Cr")

# --- Working capital impact ---
wc_current = 0
wc_recommended = 0
for _, row in latest.iterrows():
    _, _, cur_wc = get_kpi_for_strategy(row, row["current_strategy"])
    _, _, rec_wc = get_kpi_for_strategy(row, row["model_recommended_strategy"])
    wc_current += cur_wc
    wc_recommended += rec_wc

wc_impact = (wc_current - wc_recommended) / 100  # Lakhs → Cr
print(f"🏦 WORKING CAPITAL UNLOCKED: ₹{wc_impact:.2f} Cr")

# --- Average OTD ---
avg_otd_current = 0
avg_otd_rec = 0
cnt = 0
for _, row in latest.iterrows():
    cur_otd, _, _ = get_kpi_for_strategy(row, row["current_strategy"])
    rec_otd, _, _ = get_kpi_for_strategy(row, row["model_recommended_strategy"])
    avg_otd_current += cur_otd
    avg_otd_rec += rec_otd
    cnt += 1
avg_otd_current /= cnt
avg_otd_rec /= cnt
print(f"🚚 AVG OTD: Current {avg_otd_current:.1f}% → Recommended {avg_otd_rec:.1f}%")

# --- Risk Flags ---
low_otd = latest[latest["predicted_otd_pct"] < 85]
high_conc = latest[latest["supplier_conc_domestic"] > 0.5]
print(f"\n⚠️ RISK FLAGS:")
print(f"  Low OTD (<85%): {len(low_otd)} SKUs")
print(f"  Vendor Concentration (>50%): {len(high_conc)} SKUs")

# ============================================================
# 5. PER-SKU TABLE (matching dashboard format)
# ============================================================
print(f"\n{'='*90}")
print("PER-SKU RECOMMENDATIONS")
print(f"{'='*90}")
print(f"{'SKU':<6s} {'Name':<38s} {'Curr':>5s} {'→Opt':>5s} {'Health':<14s} {'OTD%':>5s} {'LT':>4s} {'Sav%':>5s} {'Move'}")
print("-" * 110)

for _, row in latest.sort_values("model_health_flag", ascending=True).iterrows():
    cur_otd, cur_lt, _ = get_kpi_for_strategy(row, row["current_strategy"])
    rec_otd, rec_lt, _ = get_kpi_for_strategy(row, row["model_recommended_strategy"])

    print(f"{row['sku_id']:<6s} {row['sku_name'][:37]:<38s} {row['current_strategy']:>5s} "
          f"{'→'+row['model_recommended_strategy']:>5s} {row['model_health_flag']:<14s} "
          f"{rec_otd:>5.1f} {rec_lt:>4.0f} {row['savings_pct']:>5.2f} {row['model_recommended_move']}")

# ============================================================
# 6. STRATEGY-LEVEL TAB VIEW (like the dashboard tabs)
# ============================================================
for strat in ["Local", "Global", "Mix"]:
    subset = latest[latest["model_recommended_strategy"] == strat]
    if len(subset) == 0:
        continue

    print(f"\n{'='*90}")
    print(f"TAB: {strat.upper()} ({len(subset)} SKUs)")

    tab_spend = subset["annual_spend_cr"].sum()

    tab_otd = []
    tab_wc_total = 0
    for _, row in subset.iterrows():
        otd, lt, wc = get_kpi_for_strategy(row, strat)
        tab_otd.append(otd)
        tab_wc_total += wc

    avg_tab_otd = np.mean(tab_otd)
    n_optimal = len(subset[subset["model_health_flag"] == "Optimal"])
    n_watch = len(subset[subset["model_health_flag"] == "Watchlist"])
    n_switch = len(subset[subset["model_health_flag"] == "Switch Needed"])

    print(f"  Total Spend: ₹{tab_spend:.1f} Cr  |  Avg OTD: {avg_tab_otd:.1f}%  |  "
          f"WC: ₹{tab_wc_total/100:.2f} Cr  |  Health: {n_optimal}G/{n_watch}Y/{n_switch}R")
    print(f"  {'Name':<38s} {'Cost/unit':>10s} {'OTD%':>6s} {'LT':>5s} {'Health':<14s} {'Move'}")
    print(f"  {'-'*95}")

    for _, row in subset.iterrows():
        otd, lt, wc = get_kpi_for_strategy(row, strat)
        # unit cost
        cost_map = {"Local": row["domestic_landed_cost_inr"], "Global": row["imported_landed_cost_inr"], "Mix": row["mix_landed_cost_inr"]}
        unit_cost = cost_map[strat]
        unit = "kg" if row["category"] not in ["Secondary Packaging", "Primary Packaging"] else "unit"

        print(f"  {row['sku_name'][:37]:<38s} ₹{unit_cost:>8.2f}/{unit:<3s} {otd:>5.1f}% {lt:>4.0f}d "
              f"{row['model_health_flag']:<14s} {row['model_recommended_move']}")

# ============================================================
# 7. SAVE DASHBOARD DATA AS JSON
# ============================================================
dashboard_output = {
    "portfolio_summary": {
        "total_spend_cr": round(total_spend, 1),
        "potential_savings_cr": round(total_savings, 2),
        "working_capital_unlocked_cr": round(wc_impact, 2),
        "avg_otd_current_pct": round(avg_otd_current, 1),
        "avg_otd_recommended_pct": round(avg_otd_rec, 1),
        "portfolio_health": {"green": n_green, "yellow": n_yellow, "red": n_red},
        "strategy_split": {s: int(strat_counts.get(s, 0)) for s in ["Local", "Global", "Mix"]},
    },
    "sku_recommendations": [],
}

for _, row in latest.iterrows():
    cur_otd, cur_lt, cur_wc = get_kpi_for_strategy(row, row["current_strategy"])
    rec_otd, rec_lt, rec_wc = get_kpi_for_strategy(row, row["model_recommended_strategy"])

    cost_map = {"Local": row["domestic_landed_cost_inr"], "Global": row["imported_landed_cost_inr"], "Mix": row["mix_landed_cost_inr"]}

    dashboard_output["sku_recommendations"].append({
        "sku_id": row["sku_id"],
        "sku_name": row["sku_name"],
        "category": row["category"],
        "current_strategy": row["current_strategy"],
        "recommended_strategy": row["model_recommended_strategy"],
        "model_confidence": round(row["model_confidence"], 3),
        "health_flag": row["model_health_flag"],
        "recommended_move": row["model_recommended_move"],
        "current_kpis": {
            "unit_cost_inr": round(cost_map.get(row["current_strategy"], 0), 2),
            "otd_pct": round(cur_otd, 1),
            "lead_time_days": round(cur_lt, 0),
            "wc_lakhs": round(cur_wc, 2),
        },
        "recommended_kpis": {
            "unit_cost_inr": round(cost_map.get(row["model_recommended_strategy"], 0), 2),
            "otd_pct": round(rec_otd, 1),
            "lead_time_days": round(rec_lt, 0),
            "wc_lakhs": round(rec_wc, 2),
        },
        "savings_pct": round(row["savings_pct"], 2),
        "annual_savings_cr": round(row["potential_savings_cr"], 2),
    })

class NpEncoder(json.JSONEncoder):
    def default(self, obj):
        if isinstance(obj, (np.integer,)):
            return int(obj)
        if isinstance(obj, (np.floating,)):
            return float(obj)
        if isinstance(obj, np.ndarray):
            return obj.tolist()
        return super().default(obj)

with open(f"{OUT_DIR}/dashboard_output.json", "w") as f:
    json.dump(dashboard_output, f, indent=2, cls=NpEncoder)

print(f"\n\n✅ Dashboard output saved to dashboard_output.json")
print("Done!")
