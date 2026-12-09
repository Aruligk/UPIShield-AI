"""
STEP 3 - FEATURE EXTRACTION
---------------------------
Raw columns are turned into numbers a model can learn from. See
upishield_common.extract_features for every formula.

Output: data/features.csv   (25 features + is_fraud)
"""
import pandas as pd
from upishield_common import extract_features, FEATURES

df = pd.read_csv("data/upi_transactions_clean.csv")
X = extract_features(df)
X["is_fraud"] = df["is_fraud"].values
X.to_csv("data/features.csv", index=False)

print(f"{len(FEATURES)} features created for {len(X)} transactions:\n")
print(X.groupby("is_fraud")[["amount_to_avg_ratio", "amount_to_balance_ratio", "is_night",
                            "txns_last_1h", "receiver_complaints", "suspicious_remark",
                            "type_COLLECT", "is_new_account"]].mean().round(3).T)
