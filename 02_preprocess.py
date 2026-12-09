"""
STEP 2 - DATA PREPROCESSING
---------------------------
Cleans the raw file. Only rules that do NOT depend on the whole dataset are done
here (duplicates, wrong values, text fixes, date parsing). Filling missing numbers
(median imputation) and scaling are done inside the model Pipeline in step 4,
fitted on the TRAINING data only - this avoids "data leakage".

Output: data/upi_transactions_clean.csv
"""
import pandas as pd
from upishield_common import UPI_LIMIT

df = pd.read_csv("data/upi_transactions_raw.csv")
print("Raw shape:", df.shape)
print("\nMissing values per column:\n", df.isna().sum()[df.isna().sum() > 0])

# 1. remove duplicate transactions (same transaction_id)
before = len(df)
df = df.drop_duplicates(subset="transaction_id")
print(f"\nDuplicates removed: {before - len(df)}")

# 2. remove impossible amounts (<=0 or above the UPI per-transaction limit)
before = len(df)
df = df[(df["amount"] > 0) & (df["amount"] <= UPI_LIMIT)]
print(f"Invalid amounts removed: {before - len(df)}")

# 3. fix text columns: strip spaces, same case
df["txn_type"] = df["txn_type"].str.strip().str.upper()
df["receiver_category"] = df["receiver_category"].str.strip().str.lower()
df["remark"] = df["remark"].fillna("").str.strip().str.lower()   # no remark = empty text

# 4. parse timestamp -> hour and day of week
df["timestamp"] = pd.to_datetime(df["timestamp"])
df["hour"] = df["timestamp"].dt.hour
df["day_of_week"] = df["timestamp"].dt.dayofweek      # Mon=0 ... Sun=6

# 5. numeric columns that still have NaN are filled later in the Pipeline
print("\nStill missing (will be median-imputed in the pipeline):")
print(df[["sender_avg_amount", "account_age_days", "receiver_complaints"]].isna().sum())

df.to_csv("data/upi_transactions_clean.csv", index=False)
print("\nClean shape:", df.shape)
print("Fraud rate: %.2f%%" % (df["is_fraud"].mean() * 100))
