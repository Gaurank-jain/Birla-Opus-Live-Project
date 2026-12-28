"""
STEP 1: Generate SKU-level training dataset for Birla Opus Procurement Strategy Model.

Maps each raw material SKU to features and a labeled optimal strategy (Local/Global/Mix),
plus KPI outcomes (landed cost, OTD%, lead time, working capital impact, savings potential).

Creates ~560 training samples: 20 SKUs × 28 quarterly observations.
"""

import pandas as pd
import numpy as np
import json
import os

np.random.seed(42)

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DATA_DIR = os.path.join(BASE_DIR, "birla_opus_data")
OUT_DIR = BASE_DIR
os.makedirs(OUT_DIR, exist_ok=True)

# ============================================================
# 1. DEFINE THE 20 SKUs (matching dashboard's "20 SKUs" portfolio)
# ============================================================
# cost_domestic_mult / cost_imported_mult = relative cost multipliers
# Higher domestic_mult means domestic is MORE expensive (e.g., TiO2 domestic = lower quality, needs more)
skus = [
    {"sku_id":"SKU-001","name":"Rutile TiO₂ (R-902+)","category":"Pigments & Opacifiers","material":"titanium_dioxide_rutile","unit":"kg","annual_volume_tons":12000,"current_strategy":"Global","import_share_pct":85,"cost_dom_mult":1.35,"cost_imp_mult":1.0,"quality_weight":0.25},
    {"sku_id":"SKU-002","name":"Anatase TiO₂ (Economy)","category":"Pigments & Opacifiers","material":"titanium_dioxide_rutile","unit":"kg","annual_volume_tons":4000,"current_strategy":"Mix","import_share_pct":40,"cost_dom_mult":1.10,"cost_imp_mult":1.0,"quality_weight":0.15},
    {"sku_id":"SKU-003","name":"Pure Acrylic Emulsion (Ext)","category":"Binders & Resins","material":"acrylic_emulsion","unit":"kg","annual_volume_tons":18000,"current_strategy":"Local","import_share_pct":5,"cost_dom_mult":0.70,"cost_imp_mult":1.0,"quality_weight":0.10},
    {"sku_id":"SKU-004","name":"Styrene-Acrylic Copolymer","category":"Binders & Resins","material":"acrylic_emulsion","unit":"kg","annual_volume_tons":8000,"current_strategy":"Local","import_share_pct":10,"cost_dom_mult":0.75,"cost_imp_mult":1.0,"quality_weight":0.12},
    {"sku_id":"SKU-005","name":"Alkyd Resin (Long Oil)","category":"Binders & Resins","material":"alkyd_resin","unit":"kg","annual_volume_tons":5000,"current_strategy":"Local","import_share_pct":8,"cost_dom_mult":0.80,"cost_imp_mult":1.0,"quality_weight":0.10},
    {"sku_id":"SKU-006","name":"Calcium Carbonate (CaCO₃ Extender)","category":"Extenders & Fillers","material":"calcium_carbonate","unit":"kg","annual_volume_tons":25000,"current_strategy":"Local","import_share_pct":0,"cost_dom_mult":0.60,"cost_imp_mult":1.0,"quality_weight":0.05},
    {"sku_id":"SKU-007","name":"Calcined Kaolin Clay","category":"Extenders & Fillers","material":"kaolin_clay","unit":"kg","annual_volume_tons":8000,"current_strategy":"Local","import_share_pct":5,"cost_dom_mult":0.65,"cost_imp_mult":1.0,"quality_weight":0.08},
    {"sku_id":"SKU-008","name":"Talc (Micronized)","category":"Extenders & Fillers","material":"calcium_carbonate","unit":"kg","annual_volume_tons":3000,"current_strategy":"Local","import_share_pct":0,"cost_dom_mult":0.55,"cost_imp_mult":1.0,"quality_weight":0.05},
    {"sku_id":"SKU-009","name":"Mineral Turpentine Oil (MTO)","category":"Solvents & Thinners","material":"mineral_turpentine_oil","unit":"L","annual_volume_tons":6000,"current_strategy":"Local","import_share_pct":0,"cost_dom_mult":0.70,"cost_imp_mult":1.0,"quality_weight":0.05},
    {"sku_id":"SKU-010","name":"Specialty Regional Hydrocarbon Solvents","category":"Solvents & Thinners","material":"mineral_turpentine_oil","unit":"L","annual_volume_tons":4000,"current_strategy":"Local","import_share_pct":15,"cost_dom_mult":0.90,"cost_imp_mult":1.0,"quality_weight":0.10},
    {"sku_id":"SKU-011","name":"Phthalo Blue 15:3 (CI 74160)","category":"Organic Pigments","material":"phthalocyanine_blue","unit":"kg","annual_volume_tons":800,"current_strategy":"Mix","import_share_pct":55,"cost_dom_mult":1.15,"cost_imp_mult":0.90,"quality_weight":0.20},
    {"sku_id":"SKU-012","name":"Iron Oxide Yellow 920","category":"Inorganic Pigments","material":"iron_oxide_yellow","unit":"kg","annual_volume_tons":2500,"current_strategy":"Mix","import_share_pct":35,"cost_dom_mult":0.95,"cost_imp_mult":0.85,"quality_weight":0.15},
    {"sku_id":"SKU-013","name":"Carbon Black (Lamp)","category":"Inorganic Pigments","material":"iron_oxide_yellow","unit":"kg","annual_volume_tons":500,"current_strategy":"Global","import_share_pct":70,"cost_dom_mult":1.30,"cost_imp_mult":0.80,"quality_weight":0.18},
    {"sku_id":"SKU-014","name":"Vinyl Acetate Monomer (VAM)","category":"Monomers & Intermediates","material":"vinyl_acetate_monomer","unit":"kg","annual_volume_tons":6000,"current_strategy":"Global","import_share_pct":80,"cost_dom_mult":1.25,"cost_imp_mult":0.95,"quality_weight":0.15},
    {"sku_id":"SKU-015","name":"Dispersing Agent (Polymeric)","category":"Additives","material":"dispersing_agent","unit":"kg","annual_volume_tons":400,"current_strategy":"Mix","import_share_pct":45,"cost_dom_mult":1.05,"cost_imp_mult":0.92,"quality_weight":0.20},
    {"sku_id":"SKU-016","name":"Defoamer (Silicone-based)","category":"Additives","material":"defoamer_silicone","unit":"kg","annual_volume_tons":300,"current_strategy":"Mix","import_share_pct":50,"cost_dom_mult":1.10,"cost_imp_mult":0.88,"quality_weight":0.22},
    {"sku_id":"SKU-017","name":"Thickener HEC (Natrosol)","category":"Additives","material":"thickener_hec","unit":"kg","annual_volume_tons":350,"current_strategy":"Global","import_share_pct":75,"cost_dom_mult":1.40,"cost_imp_mult":0.85,"quality_weight":0.18},
    {"sku_id":"SKU-018","name":"In-Can Preservative (BIT)","category":"Additives","material":"dispersing_agent","unit":"kg","annual_volume_tons":150,"current_strategy":"Global","import_share_pct":90,"cost_dom_mult":1.50,"cost_imp_mult":0.82,"quality_weight":0.20},
    {"sku_id":"SKU-019","name":"Corrugated Cartons & Printed Labels","category":"Secondary Packaging","material":"calcium_carbonate","unit":"unit","annual_volume_tons":2000,"current_strategy":"Local","import_share_pct":0,"cost_dom_mult":0.50,"cost_imp_mult":1.0,"quality_weight":0.03},
    {"sku_id":"SKU-020","name":"HDPE Containers (1L–20L)","category":"Primary Packaging","material":"acrylic_emulsion","unit":"unit","annual_volume_tons":3000,"current_strategy":"Local","import_share_pct":0,"cost_dom_mult":0.55,"cost_imp_mult":1.0,"quality_weight":0.05},
]

# ============================================================
# 2. LOAD SUPPORTING DATA
# ============================================================
commodity_files = {
    "titanium_dioxide_rutile": ("commodity_prices/tio2_price_index.csv", "tio2_approx_usd_per_ton"),
    "acrylic_emulsion": ("commodity_prices/acrylic_resin_mma_monthly.csv", "mma_usd_per_ton"),
    "calcium_carbonate": ("commodity_prices/calcium_carbonate_monthly.csv", "caco3_usd_per_ton"),
    "mineral_turpentine_oil": ("commodity_prices/solvents_mto_monthly.csv", "solvent_mto_usd_per_ton"),
    "phthalocyanine_blue": ("commodity_prices/pigment_blue15_monthly.csv", "pigment_blue15_usd_per_kg"),
    "iron_oxide_yellow": ("commodity_prices/pigment_blue15_monthly.csv", "pigment_blue15_usd_per_kg"),
    "vinyl_acetate_monomer": ("commodity_prices/acrylic_resin_mma_monthly.csv", "mma_usd_per_ton"),
    "alkyd_resin": ("commodity_prices/naphtha_monthly.csv", "naphtha_usd_per_ton"),
    "dispersing_agent": ("commodity_prices/acrylic_resin_mma_monthly.csv", "mma_usd_per_ton"),
    "defoamer_silicone": ("commodity_prices/solvents_mto_monthly.csv", "solvent_mto_usd_per_ton"),
    "thickener_hec": ("commodity_prices/acrylic_resin_mma_monthly.csv", "mma_usd_per_ton"),
    "kaolin_clay": ("commodity_prices/calcium_carbonate_monthly.csv", "caco3_usd_per_ton"),
}

fx = pd.read_csv(f"{DATA_DIR}/exchange_rates/usd_inr_monthly.csv")
suppliers = pd.read_csv(f"{DATA_DIR}/supplier_profiles.csv")
freight = pd.read_csv(f"{DATA_DIR}/shipping/container_freight_asia_india.csv")
demand = pd.read_csv(f"{DATA_DIR}/india_demand_indicators.csv")

# ============================================================
# 3. FEATURE ENGINEERING
# ============================================================
quarters = []
for year in range(2020, 2027):
    for q in range(1, 5):
        month = (q - 1) * 3 + 1
        if f"{year}-{month:02d}-01" <= "2026-10-01":
            quarters.append(f"{year}-{month:02d}-01")

training_rows = []

for sku in skus:
    mat = sku["material"]

    mat_suppliers = suppliers[suppliers["primary_material"] == mat]
    domestic_sup = mat_suppliers[mat_suppliers["source_type"] == "domestic"]
    imported_sup = mat_suppliers[mat_suppliers["source_type"] == "imported"]

    n_dom = len(domestic_sup)
    n_imp = len(imported_sup)

    avg_q_dom = domestic_sup["quality_score"].mean() if n_dom > 0 else 0.6
    avg_q_imp = imported_sup["quality_score"].mean() if n_imp > 0 else 0.6
    avg_otif_dom = domestic_sup["otif_delivery_rate"].mean() if n_dom > 0 else 0.70
    avg_otif_imp = imported_sup["otif_delivery_rate"].mean() if n_imp > 0 else 0.75
    avg_lt_dom = domestic_sup["avg_lead_time_days"].mean() if n_dom > 0 else 30
    avg_lt_imp = imported_sup["avg_lead_time_days"].mean() if n_imp > 0 else 60
    avg_geo_risk = mat_suppliers["geopolitical_risk_score"].mean() if len(mat_suppliers) > 0 else 0.5
    avg_esg = mat_suppliers["esg_score"].mean() if len(mat_suppliers) > 0 else 50
    is_bw_int = int(any(mat_suppliers["is_backward_integrated"])) if len(mat_suppliers) > 0 else 0

    # Concentration: HHI-like measure
    conc_dom = 1.0 / max(n_dom, 1)  # higher = more concentrated = riskier
    conc_imp = 1.0 / max(n_imp, 1)

    price_file, price_col = commodity_files[mat]
    price_df = pd.read_csv(f"{DATA_DIR}/{price_file}")

    for qi, qdate in enumerate(quarters):
        idx = min(qi * 3, len(price_df) - 1)  # quarterly from monthly data

        usd_inr = fx.iloc[min(idx, len(fx)-1)]["usd_inr_rate"]
        container_rate = freight.iloc[min(idx, len(freight)-1)]["container_freight_usd_per_40ft"]
        cement_idx = demand.iloc[min(idx, len(demand)-1)]["cement_production_index"]
        paint_idx = demand.iloc[min(idx, len(demand)-1)]["paint_demand_index"]

        base_price_usd = float(price_df.iloc[idx][price_col])

        # Volatility (trailing 6 months)
        start = max(0, idx - 6)
        window = price_df.iloc[start:idx+1][price_col].astype(float)
        vol = (window.std() / window.mean()) if len(window) > 1 and window.mean() > 0 else 0

        # ---- LANDED COST MODEL (INR per unit) ----
        # Domestic: base × domestic multiplier × INR conversion
        dom_cost_inr = base_price_usd * sku["cost_dom_mult"] * usd_inr
        dom_cost_inr += base_price_usd * 0.02 * usd_inr  # ~2% local logistics

        # Imported: base × import multiplier × INR + freight + customs
        imp_cost_inr = base_price_usd * sku["cost_imp_mult"] * usd_inr
        freight_per_unit = (container_rate / 20) * usd_inr / 1000  # per kg approx
        customs = base_price_usd * 0.075 * usd_inr  # 7.5% basic customs duty
        imp_cost_inr += freight_per_unit + customs

        # Mix: weighted average with diversification overhead
        mix_cost_inr = 0.50 * dom_cost_inr + 0.50 * imp_cost_inr + base_price_usd * 0.01 * usd_inr  # 1% dual-source overhead

        # ---- OTD MODEL ----
        # Freight pressure affects imported OTD
        freight_pressure = min(1, container_rate / 5000)  # normalized, high freight = port congestion

        otd_local = min(99, max(70, (avg_otif_dom * 100) + np.random.normal(0, 2)))
        otd_global = min(98, max(60, (avg_otif_imp * 100) - freight_pressure * 5 + np.random.normal(0, 3)))
        otd_mix = 0.55 * otd_local + 0.45 * otd_global + np.random.normal(0, 1)

        # ---- LEAD TIME MODEL ----
        lt_local = max(2, avg_lt_dom + np.random.normal(0, 1))
        lt_global = max(14, avg_lt_imp + freight_pressure * 10 + np.random.normal(0, 3))
        lt_mix = 0.5 * lt_local + 0.5 * lt_global

        # ---- WORKING CAPITAL (in Lakhs) ----
        annual_spend_inr = sku["annual_volume_tons"] * base_price_usd * usd_inr
        daily_spend = annual_spend_inr / 365

        wc_local = (lt_local * 1.5 * daily_spend) / 1e5  # Lakhs
        wc_global = (lt_global * 2.0 * daily_spend) / 1e5
        wc_mix = (lt_mix * 1.5 * daily_spend) / 1e5

        # ---- RISK COMPOSITE ----
        risk_local = 0.3 * conc_dom + 0.3 * (1 - avg_otif_dom) + 0.2 * vol + 0.2 * 0.2
        risk_global = 0.25 * conc_imp + 0.25 * avg_geo_risk + 0.2 * (1 - avg_otif_imp) + 0.15 * (usd_inr / 100) + 0.15 * vol
        risk_mix = 0.35 * risk_local + 0.35 * risk_global + 0.30 * 0.15  # diversification benefit

        # ---- STRATEGY SCORING ----
        def score_strategy(cost, otd, lt, wc, risk, quality):
            # Normalize each KPI to 0-1 (higher is better)
            all_costs = [dom_cost_inr, imp_cost_inr, mix_cost_inr]
            max_cost = max(all_costs)
            min_cost = min(all_costs)
            cost_n = 1 - ((cost - min_cost) / (max_cost - min_cost + 0.01))

            otd_n = otd / 100

            all_lt = [lt_local, lt_global, lt_mix]
            max_lt = max(all_lt)
            min_lt = min(all_lt)
            lt_n = 1 - ((lt - min_lt) / (max_lt - min_lt + 0.01))

            all_wc = [wc_local, wc_global, wc_mix]
            max_wc = max(all_wc)
            wc_n = 1 - (wc / (max_wc + 0.01))

            risk_n = 1 - risk

            # Weighted: cost 25%, OTD 20%, lead time 15%, WC 15%, risk 15%, quality 10%
            return (0.25 * cost_n + 0.20 * otd_n + 0.15 * lt_n +
                    0.15 * wc_n + 0.15 * risk_n + 0.10 * quality)

        s_local = score_strategy(dom_cost_inr, otd_local, lt_local, wc_local, risk_local, avg_q_dom)
        s_global = score_strategy(imp_cost_inr, otd_global, lt_global, wc_global, risk_global, avg_q_imp)
        s_mix = score_strategy(mix_cost_inr, otd_mix, lt_mix, wc_mix, risk_mix, max(avg_q_dom, avg_q_imp))

        scores = {"Local": s_local, "Global": s_global, "Mix": s_mix}
        optimal = max(scores, key=scores.get)

        # Domain overrides
        if is_bw_int and mat in ["acrylic_emulsion", "alkyd_resin"]:
            optimal = "Local"  # backward integration advantage
        if n_dom == 0 and n_imp > 0:
            optimal = "Global"  # no domestic option
        if n_dom == 0 and n_imp == 0:
            optimal = "Mix"

        # If Global wins but very high freight → push to Mix
        if optimal == "Global" and container_rate > 4000 and n_dom > 0:
            if s_mix > s_global - 0.03:
                optimal = "Mix"

        # Health flag
        cs = sku["current_strategy"]
        cs_score = scores.get(cs, 0)
        opt_score = scores.get(optimal, 0)

        if cs == optimal:
            health = "Optimal"
        elif cs_score > opt_score - 0.03:
            health = "Watchlist"
        else:
            health = "Switch Needed"

        # Savings
        cost_map = {"Local": dom_cost_inr, "Global": imp_cost_inr, "Mix": mix_cost_inr}
        current_cost = cost_map.get(cs, mix_cost_inr)
        optimal_cost = cost_map.get(optimal, mix_cost_inr)
        savings_pct = max(0, (current_cost - optimal_cost) / (current_cost + 0.01) * 100)
        annual_savings_cr = savings_pct / 100 * annual_spend_inr / 1e7

        # Recommended move
        if health == "Optimal":
            if cs == "Local":
                rec_move = "Stay Local"
            elif cs == "Global":
                rec_move = "Stay Global"
            else:
                rec_move = "Maintain Mix"
        elif optimal == "Mix":
            rec_move = f"Move to Mix (50/50)"
        elif optimal == "Local":
            rec_move = "Switch to Local"
        elif optimal == "Global":
            rec_move = "Switch to Global"
        else:
            rec_move = "Review Terms"

        row = {
            "sku_id": sku["sku_id"], "sku_name": sku["name"], "category": sku["category"],
            "material": mat, "quarter": qdate, "current_strategy": cs,
            # --- Features ---
            "annual_volume_tons": sku["annual_volume_tons"],
            "import_share_pct": sku["import_share_pct"],
            "n_domestic_suppliers": n_dom,
            "n_imported_suppliers": n_imp,
            "is_backward_integrated": is_bw_int,
            "usd_inr_rate": round(usd_inr, 2),
            "container_freight_rate": round(container_rate, 0),
            "commodity_price_usd": round(base_price_usd, 2),
            "price_volatility_6m": round(vol, 4),
            "cement_demand_index": round(cement_idx, 1),
            "paint_demand_index": round(paint_idx, 1),
            "avg_quality_domestic": round(avg_q_dom, 3),
            "avg_quality_imported": round(avg_q_imp, 3),
            "avg_otif_domestic": round(avg_otif_dom, 3),
            "avg_otif_imported": round(avg_otif_imp, 3),
            "avg_lead_domestic_days": round(avg_lt_dom, 1),
            "avg_lead_imported_days": round(avg_lt_imp, 1),
            "avg_geopolitical_risk": round(avg_geo_risk, 3),
            "avg_esg_score": round(avg_esg, 1),
            "supplier_conc_domestic": round(conc_dom, 3),
            "supplier_conc_imported": round(conc_imp, 3),
            "cost_dom_mult": sku["cost_dom_mult"],
            "cost_imp_mult": sku["cost_imp_mult"],
            "quality_weight": sku["quality_weight"],
            "domestic_landed_cost_inr": round(dom_cost_inr, 2),
            "imported_landed_cost_inr": round(imp_cost_inr, 2),
            "mix_landed_cost_inr": round(mix_cost_inr, 2),
            # --- KPI Outputs ---
            "otd_local_pct": round(otd_local, 1),
            "otd_global_pct": round(otd_global, 1),
            "otd_mix_pct": round(otd_mix, 1),
            "lead_time_local_days": round(lt_local, 0),
            "lead_time_global_days": round(lt_global, 0),
            "lead_time_mix_days": round(lt_mix, 0),
            "wc_local_lakhs": round(wc_local, 2),
            "wc_global_lakhs": round(wc_global, 2),
            "wc_mix_lakhs": round(wc_mix, 2),
            "risk_local": round(risk_local, 3),
            "risk_global": round(risk_global, 3),
            "risk_mix": round(risk_mix, 3),
            "score_local": round(s_local, 4),
            "score_global": round(s_global, 4),
            "score_mix": round(s_mix, 4),
            # --- Labels ---
            "optimal_strategy": optimal,
            "health_flag": health,
            "savings_pct": round(savings_pct, 2),
            "annual_savings_cr": round(annual_savings_cr, 2),
            "recommended_move": rec_move,
        }
        training_rows.append(row)

df = pd.DataFrame(training_rows)
df.to_csv(f"{OUT_DIR}/training_data.csv", index=False)

print(f"Training dataset: {len(df)} rows × {len(df.columns)} columns")
print(f"\n--- Strategy distribution ---")
print(df["optimal_strategy"].value_counts())
print(f"\n--- Health flag distribution ---")
print(df["health_flag"].value_counts())
print(f"\n--- By SKU (latest quarter) ---")
latest = df[df["quarter"] == df["quarter"].max()]
for _, r in latest.iterrows():
    print(f"  {r['sku_id']} {r['sku_name'][:35]:35s} | Current: {r['current_strategy']:6s} → Optimal: {r['optimal_strategy']:6s} | {r['health_flag']:14s} | {r['recommended_move']}")
