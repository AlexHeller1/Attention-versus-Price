"""Build an analysis-ready dataset from dunnhumby 'Breakfast at the Frat'.

Merges the transaction, product, and store sheets from the original workbook
into a single store-week-product file with derived nudge variables.

Source: dunnhumby Source Files, https://www.dunnhumby.com/source-files/
"""
import pandas as pd
import numpy as np

XLSX = "frat.xlsx"

tx = pd.read_excel(XLSX, sheet_name="dh Transaction Data", header=1)
prod = pd.read_excel(XLSX, sheet_name="dh Products Lookup", header=1)
store = pd.read_excel(XLSX, sheet_name="dh Store Lookup", header=1)

d = tx.merge(prod, on="UPC", how="left").merge(
    store, left_on="STORE_NUM", right_on="STORE_ID", how="left"
)

# --- cleaning ---------------------------------------------------------------
d["WEEK_END_DATE"] = pd.to_datetime(d["WEEK_END_DATE"], errors="coerce")
d = d.dropna(subset=["WEEK_END_DATE", "UNITS", "PRICE", "BASE_PRICE"])
d = d[(d["PRICE"] > 0) & (d["BASE_PRICE"] > 0) & (d["UNITS"] >= 0)].copy()
for c in ["FEATURE", "DISPLAY", "TPR_ONLY"]:
    d[c] = d[c].fillna(0).astype(int)

# --- derived nudge variables -------------------------------------------------
# financial nudge: how deep is the price cut relative to the everyday price?
d["discount_pct"] = (d["BASE_PRICE"] - d["PRICE"]) / d["BASE_PRICE"]
d["discount_pct"] = d["discount_pct"].clip(lower=0)  # ignore tiny price rises
d["on_price_promo"] = (d["discount_pct"] > 0.05).astype(int)  # >5% off

# non-financial (salience) nudges
d["any_salience"] = ((d["FEATURE"] == 1) | (d["DISPLAY"] == 1)).astype(int)

# mutually exclusive promo condition for simple group comparisons
def condition(r):
    price = r["on_price_promo"] == 1
    sal = r["any_salience"] == 1
    if price and sal:
        return "3_price_cut_plus_salience"
    if price:
        return "2_price_cut_only"
    if sal:
        return "1_salience_only"
    return "0_no_promo"

d["promo_condition"] = d.apply(condition, axis=1)

# outcome transforms
d["log_units"] = np.log(d["UNITS"].replace(0, np.nan))
d["log_price_ratio"] = np.log(d["PRICE"] / d["BASE_PRICE"])

# convenience IDs
d["product"] = d["DESCRIPTION"].astype(str)
d["week"] = d["WEEK_END_DATE"].dt.strftime("%Y-%m-%d")

cols = [
    "WEEK_END_DATE", "week", "STORE_NUM", "STORE_NAME", "ADDRESS_STATE_PROV_CODE",
    "SEG_VALUE_NAME", "UPC", "product", "MANUFACTURER", "CATEGORY", "SUB_CATEGORY",
    "PRODUCT_SIZE", "UNITS", "VISITS", "HHS", "SPEND",
    "PRICE", "BASE_PRICE", "discount_pct", "on_price_promo",
    "FEATURE", "DISPLAY", "TPR_ONLY", "any_salience", "promo_condition",
    "log_units", "log_price_ratio",
]
d = d[cols].sort_values(["UPC", "STORE_NUM", "WEEK_END_DATE"])
d.to_csv("frat_analysis_ready.csv.gz", index=False, compression="gzip")

# --- summary ------------------------------------------------------------------
print("rows (store-week-product):", len(d))
print("products:", d["UPC"].nunique(), "| stores:", d["STORE_NUM"].nunique(),
      "| weeks:", d["week"].nunique())
print("date range:", d["WEEK_END_DATE"].min().date(), "->",
      d["WEEK_END_DATE"].max().date())
print("categories:", d["CATEGORY"].unique().tolist())
print(d["promo_condition"].value_counts(normalize=True).round(3))
print("mean units by condition:")
print(d.groupby("promo_condition")["UNITS"].mean().round(1))
