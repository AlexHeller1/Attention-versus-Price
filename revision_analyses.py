"""
revision_analyses.py

Additional analyses for the revised manuscript
"Attention versus Price: Comparing the Effects of Financial and Non-Financial
Nudges on Supermarket Purchasing" (response to reviewers, December 2026).

It reproduces every new number in the revised paper (Sections 3.5 and 3.6)
and in the response to reviewers (R2.1, R2.7, R3.1, R3.7).

Usage:
    pip install pandas numpy pyfixest
    python revision_analyses.py frat_analysis_ready.csv [output_folder]

Input: frat_analysis_ready.csv, the merged product-store-week file used by
analyse_frat.py. Outputs are written as CSV files to output_folder
(default: revision_output). All standard errors are clustered by
product-store pair, as in the main regression (Table 5).
"""
import os
import sys
import warnings

import numpy as np
import pandas as pd
import pyfixest as pf

warnings.filterwarnings("ignore")
CSV = sys.argv[1] if len(sys.argv) > 1 else "frat_analysis_ready.csv"
OUT = sys.argv[2] if len(sys.argv) > 2 else "revision_output"
os.makedirs(OUT, exist_ok=True)
VCOV = {"CRV1": "ps"}
BASE = "log_units ~ log_price_ratio + FEATURE + DISPLAY + TPR_ONLY"
PAPER_FE = "UPC + STORE_NUM + month + year"


def pct(x):
    return f"{100 * x:+.1f}%"


# ------------------------------------------------------------------ data
df = pd.read_csv(CSV, parse_dates=["WEEK_END_DATE"])
df = df[df.UNITS > 0].copy()
df["month"] = df.WEEK_END_DATE.dt.month
df["year"] = df.WEEK_END_DATE.dt.year
df["ps"] = df.UPC.astype(str) + "_" + df.STORE_NUM.astype(str)      # product-store pair
df["wk"] = df.WEEK_END_DATE.dt.strftime("%Y%m%d")                   # calendar week
df["promo"] = (df.promo_condition != "0_no_promo").astype(int)
print(f"Rows: {len(df):,}")

# ------------------------------------------------------------------ 1. Silent discounts (Section 3.5; R2.1)
print("\n1. SILENT DISCOUNTS (Section 3.5, R2.1)")
paper = pf.feols(f"{BASE} | {PAPER_FE}", data=df, vcov=VCOV)
b, e = paper.coef()["log_price_ratio"], paper.coef()["TPR_ONLY"]
print(f"  Main model (Table 5): b = {b:.3f}, e = {e:.3f}")

price_only = df[df.promo_condition == "2_price_cut_only"]
d = price_only.discount_pct.mean()
implied = np.exp(b * np.log(1 - d) + e) - 1
print(f"  Mean discount in price-cut-only weeks: {100 * d:.1f}%")
print(f"  Implied lift of a mean silent cut, exp(b*ln(1-d)+e)-1: {pct(implied)}")

# why the raw lift (Table 3) is only 17%: composition of price-cut-only weeks
share = pd.crosstab(df.promo_condition, df.CATEGORY, normalize="index")
print("  Category share of each condition (oral hygiene is over-represented in price-cut-only weeks):")
print(share.round(3).to_string())

means = df.groupby(["CATEGORY", "promo_condition"]).UNITS.mean().unstack()
lifts = means.div(means["0_no_promo"], axis=0) - 1
print("  Raw lift vs no-promotion weeks, within each category:")
print(lifts.round(3).to_string())

# price response with and without salience
inter = pf.feols(f"{BASE} + log_price_ratio:any_salience | {PAPER_FE}", data=df, vcov=VCOV)
el_silent = inter.coef()["log_price_ratio"]
el_salient = el_silent + inter.coef()["log_price_ratio:any_salience"]
print(f"  Price elasticity, silent cut: {el_silent:.3f}; cut with display or feature: {el_salient:.3f}")
print(f"  Revenue after a mean silent cut (price x quantity): {(1 - d) * (1 + implied):.3f} of normal")

pd.DataFrame({
    "quantity": ["b", "e", "mean discount (price-cut-only weeks)", "implied lift of mean silent cut",
                 "elasticity, silent cut", "elasticity, displayed or featured cut", "revenue ratio of mean silent cut"],
    "value": [b, e, d, implied, el_silent, el_salient, (1 - d) * (1 + implied)],
}).to_csv(f"{OUT}/silent_discount.csv", index=False)
share.to_csv(f"{OUT}/category_share_by_condition.csv")
pd.concat({"mean_units": means, "lift": lifts}, axis=1).to_csv(f"{OUT}/raw_lift_by_category.csv")

# ------------------------------------------------------------------ 2. Stockpiling over 12 weeks (Section 3.6; R2.7, R3.7, R3.10)
print("\n2. WEEKS BEFORE AND AFTER A PROMOTION (Section 3.6, R2.7; R3.7)")
wk0 = df.WEEK_END_DATE.min()
df["widx"] = ((df.WEEK_END_DATE - wk0).dt.days // 7).astype(int)
df = df.sort_values(["ps", "widx"])
df["pw"] = np.where(df.promo == 1, df.widx, np.nan)
df["last_p"] = df.groupby("ps").pw.transform(lambda s: s.shift(1).ffill())
df["next_p"] = df.groupby("ps").pw.transform(lambda s: s.shift(-1).bfill())
df["since"] = df.widx - df.last_p
df["until"] = df.next_p - df.widx

ordinary = df[df.promo == 0].copy()          # ordinary (non-promoted) weeks only
BINS = {"after_1": (1, 1), "after_2": (2, 2), "after_3": (3, 3), "after_4": (4, 4),
        "after_5_8": (5, 8), "after_9_12": (9, 12)}
for k, (lo, hi) in BINS.items():
    ordinary[k] = ordinary.since.between(lo, hi).astype(int)
for k in (1, 2, 3):
    ordinary[f"before_{k}"] = (ordinary.until == k).astype(int)
X = " + ".join(list(BINS) + ["before_1", "before_2", "before_3"])
# Comparison group: ordinary weeks more than 12 weeks after any promotion (or with none before).
rows = []
groups = [("All categories", ordinary)] + [(c, ordinary[ordinary.CATEGORY == c]) for c in sorted(ordinary.CATEGORY.unique())]
for name, g in groups:
    m = pf.feols(f"log_units ~ {X} | ps + CATEGORY^wk", data=g, vcov=VCOV)
    t = m.tidy()
    for term in t.index:
        rows.append({"group": name, "term": term, "coef": t.loc[term, "Estimate"],
                     "se": t.loc[term, "Std. Error"], "p": t.loc[term, "Pr(>|t|)"],
                     "pct_vs_normal": np.exp(t.loc[term, "Estimate"]) - 1})
ev = pd.DataFrame(rows)
ev.to_csv(f"{OUT}/weeks_around_promotion.csv", index=False)
order = ["before_3", "before_2", "before_1"] + list(BINS)
print("  Units sold in ordinary weeks vs a normal week (%):")
print((100 * ev.pivot(index="term", columns="group", values="pct_vs_normal").loc[order]).round(1).to_string())

# ------------------------------------------------------------------ 3. Robustness to stricter controls (R3.1, R3.7)
print("\n3. ROBUSTNESS TO STRICTER FIXED EFFECTS (R3.1, R3.7; reported in the response only)")
specs = {
    "(1) Product, store, month, year FE (Table 5)": PAPER_FE,
    "(2) Product x store FE + week FE": "ps + wk",
    "(3) Product x store FE + category x week FE": "ps + CATEGORY^wk",
    "(4) Product x store x year FE + category x week FE": "ps^year + CATEGORY^wk",
    "(5) Product x store x year FE + store x week FE": "ps^year + STORE_NUM^wk",
}
rob = []
for name, fe in specs.items():
    m = pf.feols(f"{BASE} | {fe}", data=df, vcov=VCOV)
    c = m.coef()
    rob.append({"specification": name, "N": m._N, "elasticity_b": c["log_price_ratio"],
                "feature_lift": np.exp(c["FEATURE"]) - 1, "display_lift": np.exp(c["DISPLAY"]) - 1,
                "tpr_only_e": c["TPR_ONLY"]})
rob = pd.DataFrame(rob)
rob.to_csv(f"{OUT}/robustness.csv", index=False)
print(rob.round(3).to_string(index=False))
print(f"\nDone. CSV outputs are in {OUT}/")
