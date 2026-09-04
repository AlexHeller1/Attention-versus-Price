"""
Financial vs Non-Financial Nudges — Analysis Script
====================================================
Data:  frat_analysis_ready.csv.gz  (built by build_frat_dataset.py from
       dunnhumby "Breakfast at the Frat")

The question: do non-financial "salience" nudges (in-store DISPLAY, weekly
FEATURE ad) move sales as much as financial nudges (price cuts)?

The analysis has three steps of increasing sophistication, plus two
extensions. Each step uses the SAME outcome: weekly UNITS sold of a
product in a store.

  STEP 1  Group comparison        - average sales in 4 promo conditions
  STEP 2  Within-product check    - compare each product to ITSELF
  STEP 3  Regression              - one model that separates price from salience
  EXT A   By category             - snacks vs cereal vs pizza vs oral hygiene
  EXT B   Stockpiling check       - do promos "borrow" sales from next week?

Run:  python3 analyse_frat.py
Outputs are written to the results/ folder (tables as CSV, charts as PNG).
"""

import numpy as np
import pandas as pd
from scipy import stats
import statsmodels.formula.api as smf
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import os

os.makedirs("results", exist_ok=True)

# ---------------------------------------------------------------------------
# Load the data
# ---------------------------------------------------------------------------
d = pd.read_csv("frat_analysis_ready.csv.gz", low_memory=False)
d["WEEK_END_DATE"] = pd.to_datetime(d["WEEK_END_DATE"])
print("success1")

# Seasonality controls for the regression (simple + explainable):
d["month"] = d["WEEK_END_DATE"].dt.month     # captures seasonality
d["year"] = d["WEEK_END_DATE"].dt.year       # captures overall trend

print(f"Loaded {len(d):,} store-week-product rows | "
      f"{d.UPC.nunique()} products | {d.STORE_NUM.nunique()} stores | "
      f"{d.week.nunique()} weeks")

CONDITION_LABELS = {
    "0_no_promo": "No promotion",
    "1_salience_only": "Display/feature only\n(non-financial)",
    "2_price_cut_only": "Price cut only\n(financial)",
    "3_price_cut_plus_salience": "Both",
}

print("\n" + "=" * 70)
print("STEP 1: Average weekly units by promotion condition")
print("=" * 70)

step1 = d.groupby("promo_condition")["UNITS"].agg(["mean", "median", "count"])
baseline = d.loc[d.promo_condition == "0_no_promo", "UNITS"]

rows = []
for cond, r in step1.iterrows():
    if cond == "0_no_promo":
        t, p = np.nan, np.nan
    else:
        t, p = stats.ttest_ind(d.loc[d.promo_condition == cond, "UNITS"],
                               baseline, equal_var=False)  # Welch t-test
    rows.append({
        "condition": cond,
        "mean_units": round(r["mean"], 1),
        "median_units": round(r["median"], 1),
        "n_weeks": int(r["count"]),
        "lift_vs_no_promo_pct": round(100 * (r["mean"] / step1.loc["0_no_promo", "mean"] - 1), 1),
        "t_stat_vs_no_promo": round(t, 1) if not np.isnan(t) else "",
        "p_value": ("<0.001" if (not np.isnan(p) and p < 0.001)
                    else (round(p, 3) if not np.isnan(p) else "")),
    })
step1_table = pd.DataFrame(rows)
print(step1_table.to_string(index=False))
step1_table.to_csv("results/step1_group_means.csv", index=False)

# Bar chart
fig, ax = plt.subplots(figsize=(8, 5))
order = ["0_no_promo", "1_salience_only", "2_price_cut_only",
         "3_price_cut_plus_salience"]
vals = [step1.loc[c, "mean"] for c in order]
colors = ["#9aa0a6", "#1a73e8", "#e8710a", "#188038"]
bars = ax.bar([CONDITION_LABELS[c] for c in order], vals, color=colors)
for b, v in zip(bars, vals):
    ax.text(b.get_x() + b.get_width() / 2, v + 0.6, f"{v:.1f}",
            ha="center", fontsize=11, fontweight="bold")
ax.set_ylabel("Average weekly units sold")
ax.set_title("A display or feature ad (no price change) outsells a price cut")
for _s in ("top", "right"):
    ax.spines[_s].set_visible(False)
plt.tight_layout()
plt.savefig("results/fig1_group_means.png", dpi=150)
plt.close()
print("\n" + "=" * 70)
print("STEP 2: Within-product lift (each product vs its own normal weeks)")
print("=" * 70)

ps = (d.groupby(["UPC", "STORE_NUM", "promo_condition"])["UNITS"]
        .mean().unstack("promo_condition"))
ps = ps.dropna(subset=["0_no_promo"])
lifts = {}
for cond in ["1_salience_only", "2_price_cut_only", "3_price_cut_plus_salience"]:
    ratio = (ps[cond] / ps["0_no_promo"]).dropna()
    lifts[cond] = ratio

step2_table = pd.DataFrame({
    "condition": list(lifts.keys()),
    "median_lift_x": [round(v.median(), 2) for v in lifts.values()],
    "mean_lift_x": [round(v.mean(), 2) for v in lifts.values()],
    "pct_of_product_stores_with_lift>1": [round(100 * (v > 1).mean(), 1)
                                          for v in lifts.values()],
    "n_product_store_pairs": [len(v) for v in lifts.values()],
})
print(step2_table.to_string(index=False))
step2_table.to_csv("results/step2_within_product_lifts.csv", index=False)

print("\n" + "=" * 70)
print("STEP 3: Demand regression with product/store/season controls")
print("=" * 70)

reg = d.dropna(subset=["log_units"]).copy()
reg["cluster"] = reg["UPC"].astype(str) + "_" + reg["STORE_NUM"].astype(str)

FORMULA = ("log_units ~ log_price_ratio + FEATURE + DISPLAY + TPR_ONLY"
           " + C(UPC) + C(STORE_NUM) + C(month) + C(year)")
m = smf.ols(FORMULA, data=reg).fit(
    cov_type="cluster", cov_kwds={"groups": reg["cluster"]})

el = m.params["log_price_ratio"]
out = []
for v, label in [("log_price_ratio", "Price elasticity"),
                 ("FEATURE", "Feature ad (non-financial)"),
                 ("DISPLAY", "In-store display (non-financial)"),
                 ("TPR_ONLY", "Unadvertised price cut flag")]:
    coef, se, p = m.params[v], m.bse[v], m.pvalues[v]
    row = {"variable": label, "coef": round(coef, 3), "se": round(se, 3),
           "p_value": "<0.001" if p < 0.001 else round(p, 3)}
    if v in ("FEATURE", "DISPLAY"):
        row["units_lift_pct"] = round(100 * (np.exp(coef) - 1), 1)
        # exact price-equivalent: the price cut p* with b*log(1-p*) = -coef
        row["price_equivalent_cut_pct"] = round(
            100 * (1 - np.exp(-coef / abs(el))), 1)
    out.append(row)
step3_table = pd.DataFrame(out)
print(step3_table.to_string(index=False))
print(f"\nR-squared: {m.rsquared:.3f} | N = {int(m.nobs):,}")
step3_table.to_csv("results/step3_regression_main.csv", index=False)

with open("results/step3_full_regression_output.txt", "w") as f:
    f.write(str(m.summary()))


MONTHS = {1: "Jan", 2: "Feb", 3: "Mar", 4: "Apr", 5: "May", 6: "Jun",
          7: "Jul", 8: "Aug", 9: "Sep", 10: "Oct", 11: "Nov", 12: "Dec"}


def _decode(name):
    """Turn a patsy term name into (group, human-readable label)."""
    if name == "Intercept":
        return ("intercept", "Intercept (baseline log-units)")
    if name == "log_price_ratio":
        return ("price", "Price elasticity: log(PRICE/BASE_PRICE)")
    if name in ("FEATURE", "DISPLAY", "TPR_ONLY"):
        pretty = {"FEATURE": "Feature ad", "DISPLAY": "In-store display",
                  "TPR_ONLY": "Unadvertised price cut (TPR only)"}[name]
        return ("salience/price-flag", pretty)
    if name.startswith("C(UPC)"):
        upc = name.split("T.")[1].rstrip("]")
        prod = reg.loc[reg.UPC.astype(str) == upc, "product"]
        lbl = prod.iloc[0] if len(prod) else upc
        return ("product", f"Product: {lbl} (UPC {upc})")
    if name.startswith("C(STORE_NUM)"):
        store = name.split("T.")[1].rstrip("]")
        return ("store", f"Store #{store}")
    if name.startswith("C(month)"):
        mo = int(name.split("T.")[1].rstrip("]"))
        return ("month", f"Month: {MONTHS.get(mo, mo)}")
    if name.startswith("C(year)"):
        yr = name.split("T.")[1].rstrip("]")
        return ("year", f"Year: {yr}")
    return ("other", name)


ci = m.conf_int()
full_rows = []
for name in m.params.index:
    coef = m.params[name]
    group, label = _decode(name)
    p = m.pvalues[name]
    row = {
        "group": group,
        "variable": label,
        "term": name,
        "coef": round(coef, 4),
        "se": round(m.bse[name], 4),
        "t_stat": round(m.tvalues[name], 2),
        "p_value": "<0.001" if p < 0.001 else round(p, 4),
        "ci_low": round(ci.loc[name, 0], 4),
        "ci_high": round(ci.loc[name, 1], 4),
        # % effect on units vs the reference level (not meaningful for price
        # elasticity, which is already a % — flagged as NA there).
        "units_effect_pct": (np.nan if group in ("price", "intercept")
                             else round(100 * (np.exp(coef) - 1), 1)),
    }
    full_rows.append(row)

full_coef = pd.DataFrame(full_rows)
# order groups so the focal variables sit on top, dummies grouped below
group_order = {"intercept": 0, "price": 1, "salience/price-flag": 2,
               "product": 3, "store": 4, "month": 5, "year": 6, "other": 7}
full_coef["_o"] = full_coef["group"].map(group_order)
full_coef = full_coef.sort_values(["_o", "term"]).drop(columns="_o")
full_coef.to_csv("results/step3_all_coefficients.csv", index=False)



# Price-equivalence chart
fig, ax = plt.subplots(figsize=(8, 4.5))
names = ["In-store display", "Feature ad"]
pe = [100 * (1 - np.exp(-m.params["DISPLAY"] / abs(el))),
      100 * (1 - np.exp(-m.params["FEATURE"] / abs(el)))]
bars = ax.barh(names, pe, color=["#1a73e8", "#188038"])
for b, v in zip(bars, pe):
    ax.text(v + 0.6, b.get_y() + b.get_height() / 2, f"{v:.0f}%",
            va="center", fontsize=12, fontweight="bold")
ax.set_xlabel("Equivalent price cut (%) needed to match the sales lift")
ax.set_title("What is a non-financial nudge worth in price terms?")
for _s in ("top", "right"):
    ax.spines[_s].set_visible(False)
plt.tight_layout()
plt.savefig("results/fig2_price_equivalents.png", dpi=150)
plt.close()

# ===========================================================================
# EXTENSION A — BY CATEGORY
# Impulse-friendly categories (snacks, pizza) vs planned ones (oral hygiene).
# Same regression, run separately within each category.
# ===========================================================================
print("\n" + "=" * 70)
print("EXTENSION A: Same regression, by product category")
print("=" * 70)

cat_rows = []
for cat, g in reg.groupby("CATEGORY"):
    mc = smf.ols(FORMULA.replace(" + C(UPC)", " + C(UPC)"), data=g).fit(
        cov_type="cluster", cov_kwds={"groups": g["cluster"]})
    e = mc.params["log_price_ratio"]
    cat_rows.append({
        "category": cat,
        "n": int(mc.nobs),
        "price_elasticity": round(e, 2),
        "display_lift_pct": round(100 * (np.exp(mc.params["DISPLAY"]) - 1), 1),
        "feature_lift_pct": round(100 * (np.exp(mc.params["FEATURE"]) - 1), 1),
        "display_price_equiv_pct": round(100 * (1 - np.exp(-mc.params["DISPLAY"] / abs(e))), 1),
        "feature_price_equiv_pct": round(100 * (1 - np.exp(-mc.params["FEATURE"] / abs(e))), 1),
    })
cat_table = pd.DataFrame(cat_rows).sort_values("display_lift_pct",
                                               ascending=False)
print(cat_table.to_string(index=False))
cat_table.to_csv("results/extA_by_category.csv", index=False)

fig, ax = plt.subplots(figsize=(9, 5))
x = np.arange(len(cat_table))
w = 0.38
ax.bar(x - w / 2, cat_table["display_lift_pct"], w, label="Display",
       color="#1a73e8")
ax.bar(x + w / 2, cat_table["feature_lift_pct"], w, label="Feature ad",
       color="#188038")
ax.set_xticks(x)
ax.set_xticklabels([c.title() for c in cat_table["category"]], fontsize=10)
ax.set_ylabel("Sales lift (% more units)")
ax.set_title("Salience nudges work hardest on impulse-friendly categories")
ax.legend()
for _s in ("top", "right"):
    ax.spines[_s].set_visible(False)
plt.tight_layout()
plt.savefig("results/fig3_by_category.png", dpi=150)
plt.close()

# ===========================================================================
# EXTENSION B — STOCKPILING CHECK (Hendel & Nevo caveat)
# If promotions just make people buy EARLIER (stockpiling), sales should
# dip in the week straight after a promotion ends. We compare units in
# no-promo weeks that FOLLOW a promo week vs no-promo weeks that don't.
# ===========================================================================
print("\n" + "=" * 70)
print("EXTENSION B: Do sales dip in the week after a promotion?")
print("=" * 70)

d = d.sort_values(["UPC", "STORE_NUM", "WEEK_END_DATE"])
d["promo_any"] = ((d.on_price_promo == 1) | (d.any_salience == 1)).astype(int)
d["prev_week_promo"] = (d.groupby(["UPC", "STORE_NUM"])["promo_any"]
                          .shift(1))
post = d[(d.promo_any == 0) & d.prev_week_promo.notna()]
after = post[post.prev_week_promo == 1]["UNITS"]
normal = post[post.prev_week_promo == 0]["UNITS"]
t, p = stats.ttest_ind(after, normal, equal_var=False)
dip = 100 * (after.mean() / normal.mean() - 1)
print(f"Normal weeks after NO promo:  mean units = {normal.mean():.1f} "
      f"(n={len(normal):,})")
print(f"Normal weeks after a promo:   mean units = {after.mean():.1f} "
      f"(n={len(after):,})")
print(f"Post-promotion difference: {dip:+.1f}%  (t={t:.1f}, "
      f"p={'<0.001' if p < 0.001 else round(p, 3)})")
pd.DataFrame([{"mean_units_after_normal_week": round(normal.mean(), 2),
               "mean_units_after_promo_week": round(after.mean(), 2),
               "post_promo_diff_pct": round(dip, 1),
               "t_stat": round(t, 1),
               "p_value": "<0.001" if p < 0.001 else round(p, 3)}]
             ).to_csv("results/extB_stockpiling_check.csv", index=False)

print("\nDone. Tables and figures saved in results/")
