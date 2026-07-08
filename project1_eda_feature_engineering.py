"""
DecodeLabs Data Science - Project 1
Advanced EDA & Feature Engineering
------------------------------------------------
Steps:
  1. Load & profile the raw data
  2. Handle missing values (statistical + business-logic reasoning)
  3. Detect & neutralize outliers via IQR
  4. Engineer new predictive features
  5. Export the cleaned, ML-ready dataset
"""

import pandas as pd
import numpy as np

INPUT_FILE = "Dataset_for_Data_Analytics.xlsx"
OUTPUT_FILE = "Dataset_cleaned_engineered.xlsx"

# ----------------------------------------------------------------
# 1. LOAD & PROFILE
# ----------------------------------------------------------------
df = pd.read_excel(INPUT_FILE)
print("Shape:", df.shape)
print("\nMissing values:\n", df.isna().sum())

# ----------------------------------------------------------------
# 2. MISSING VALUE HANDLING
# ----------------------------------------------------------------
# CouponCode is the only column with missing values (~25.75%).
# This is NOT random measurement noise -- a blank CouponCode means
# no coupon was applied at checkout. Statistically imputing it with
# the mode or KNN would fabricate a promotion that never existed.
# The correct move is to encode the absence as its own category.
df["CouponCode"] = df["CouponCode"].fillna("NoCoupon")

# Derive a clean boolean feature from that decision (feature #1)
df["HasCoupon"] = (df["CouponCode"] != "NoCoupon").astype(int)

# ----------------------------------------------------------------
# 3. OUTLIER DETECTION & NEUTRALIZATION (IQR method)
# ----------------------------------------------------------------
numeric_cols = ["Quantity", "UnitPrice", "ItemsInCart", "TotalPrice"]

outlier_report = {}
for col in numeric_cols:
    q1, q3 = df[col].quantile([0.25, 0.75])
    iqr = q3 - q1
    lower_bound = q1 - 1.5 * iqr
    upper_bound = q3 + 1.5 * iqr
    n_outliers = ((df[col] < lower_bound) | (df[col] > upper_bound)).sum()
    outlier_report[col] = {
        "lower_bound": round(lower_bound, 2),
        "upper_bound": round(upper_bound, 2),
        "n_outliers": int(n_outliers),
    }

print("\nIQR outlier report:")
for col, r in outlier_report.items():
    print(f"  {col}: bounds=({r['lower_bound']}, {r['upper_bound']}) -> {r['n_outliers']} outliers")

# Only TotalPrice has outliers. Cap (winsorize) instead of dropping rows,
# so we don't destroy any Quantity/UnitPrice/ItemsInCart signal that
# sits in the same row -- this preserves row count and sequential
# integrity (OrderID/TrackingNumber remain intact).
tp_lower = outlier_report["TotalPrice"]["lower_bound"]
tp_upper = outlier_report["TotalPrice"]["upper_bound"]

# Feature #2: flag high-value orders BEFORE capping, so the signal
# that something unusual happened isn't lost after the cap.
df["IsHighValueOrder"] = (df["TotalPrice"] > tp_upper).astype(int)

df["TotalPrice"] = np.clip(df["TotalPrice"], tp_lower, tp_upper)

# ----------------------------------------------------------------
# 4. FEATURE ENGINEERING
# ----------------------------------------------------------------
# Feature #3: time-based features from Date
df["OrderMonth"] = df["Date"].dt.month
df["OrderDayOfWeek"] = df["Date"].dt.dayofweek  # 0 = Monday
df["IsWeekend"] = (df["OrderDayOfWeek"] >= 5).astype(int)

# Feature #4: unit economics -- price per item in the cart
df["PricePerItem"] = (df["TotalPrice"] / df["ItemsInCart"]).round(2)

# ----------------------------------------------------------------
# 5. EXPORT
# ----------------------------------------------------------------
df.to_excel(OUTPUT_FILE, index=False)
print(f"\nSaved cleaned & engineered dataset to {OUTPUT_FILE}")
print("Final shape:", df.shape)
print("New columns added:", [c for c in df.columns if c not in
      ["OrderID","Date","CustomerID","Product","Quantity","UnitPrice",
       "ShippingAddress","PaymentMethod","OrderStatus","TrackingNumber",
       "ItemsInCart","CouponCode","ReferralSource","TotalPrice"]])
