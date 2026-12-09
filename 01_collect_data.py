"""
STEP 1 - DATA COLLECTION
------------------------
Real UPI fraud data is private (banks / NPCI never publish it), so we build a
SIMULATED dataset that follows how UPI fraud really behaves. Each fraud row is
created from one of 5 scam patterns; legit rows follow normal customer habits.
We also add realistic problems (missing values, duplicates, bad entries) so the
preprocessing step has real work to do.

Output: data/upi_transactions_raw.csv
"""
import numpy as np
import pandas as pd

rng = np.random.default_rng(42)
N = 25000
N_FRAUD = int(N * 0.04)                      # 4 % fraud -> imbalanced, like real life

SUSPICIOUS = ["refund", "cashback claim", "kyc update", "lottery prize", "urgent send",
              "otp", "prize money", "reward claim", "verify account", "customer care refund"]
NORMAL = ["", "", "", "rent", "food", "thanks", "groceries", "bill payment", "dinner",
          "recharge", "movie", "gift", "split", "emi", "refund for order"]  # last one is noise

# ---------- 1. normal behaviour for EVERY row (fraud rows are overwritten later) ----------
hour_w = np.array([.5, .3, .2, .2, .2, .4, 1, 2, 3, 4, 4, 4, 5, 5, 4, 4, 4, 5, 6, 6, 6, 5, 3, 1.5])
hour = rng.choice(24, N, p=hour_w / hour_w.sum())
day = rng.integers(0, 90, N)
minute, second = rng.integers(0, 60, N), rng.integers(0, 60, N)
ts = (pd.Timestamp("2026-07-01") + pd.to_timedelta(day, "D") + pd.to_timedelta(hour, "h")
      + pd.to_timedelta(minute, "m") + pd.to_timedelta(second, "s"))

sender_avg = np.clip(rng.lognormal(6.2, 0.7, N), 50, 20000).round(0)
amount = np.clip((sender_avg * rng.lognormal(0, 0.6, N)).round(0), 1, 99999)
txn_type = rng.choice(["P2P", "P2M", "QR", "BILL", "COLLECT"], N, p=[.35, .35, .15, .10, .05])
recv = np.select(
    [txn_type == "P2P", txn_type == "COLLECT", txn_type == "BILL"],
    [np.where(rng.random(N) < .10, "unknown_vpa", "individual"),
     np.where(rng.random(N) < .5, "merchant", "individual"),
     "utility"], default="merchant")
account_age = np.clip(rng.exponential(900, N) + 30, 30, 4000).astype(int)
balance = (amount * (1 + rng.exponential(6, N)) + rng.uniform(0, 2000, N)).round(0)
t24 = rng.poisson(2.5, N)
t1 = rng.binomial(t24, 0.12)
complaints = rng.poisson(0.05, N)
remark = rng.choice(NORMAL, N)

# 3 % of legit rows look a little unusual (makes the problem harder / realistic)
odd = rng.random(N) < 0.03
amount = np.where(odd & (rng.random(N) < .5), np.clip(amount * rng.uniform(4, 10, N), 1, 99999).round(0), amount)
hour = np.where(odd & (rng.random(N) < .5), rng.integers(0, 5, N), hour)
account_age = np.where(odd & (rng.random(N) < .3), rng.integers(1, 25, N), account_age)

# ---------- 2. overwrite fraud rows with scam patterns ----------
is_fraud = np.zeros(N, dtype=int)
is_fraud[rng.choice(N, N_FRAUD, replace=False)] = 1
fraud_idx = np.where(is_fraud == 1)[0]
pattern = rng.integers(0, 5, N_FRAUD)
stealth = rng.random(N_FRAUD) < 0.08           # 8 % of fraud looks completely normal

for k, i in enumerate(fraud_idx):
    if stealth[k]:
        complaints[i] = 1                       # only one weak signal
        continue
    p = pattern[k]
    if p == 0:    # collect-request scam
        txn_type[i] = "COLLECT"; recv[i] = rng.choice(["unknown_vpa", "individual"])
        amount[i] = np.clip(round(sender_avg[i] * rng.uniform(1.5, 6)), 1, 99999)
        complaints[i] = rng.poisson(3)
        if rng.random() < .7: remark[i] = rng.choice(SUSPICIOUS)
    elif p == 1:  # mule / new account, many quick transfers
        account_age[i] = rng.integers(1, 25); t24[i] = rng.poisson(9) + 3
        t1[i] = rng.binomial(t24[i], .35); recv[i] = "individual"; txn_type[i] = "P2P"
        amount[i] = np.clip(round(sender_avg[i] * rng.uniform(2, 8)), 1, 99999)
        if rng.random() < .6: hour[i] = rng.integers(0, 6)
    elif p == 2:  # account takeover - drain the balance at night
        amount[i] = np.clip(round(sender_avg[i] * rng.uniform(5, 20)), 500, 99999)
        balance[i] = round(amount[i] / rng.uniform(.85, 1.0))
        hour[i] = rng.integers(0, 6) if rng.random() < .65 else hour[i]
        txn_type[i] = "P2P"; recv[i] = rng.choice(["individual", "unknown_vpa"])
        complaints[i] = rng.poisson(1)
    elif p == 3:  # structuring: amounts just under round limits
        amount[i] = rng.choice([rng.integers(9500, 10000), rng.integers(49000, 50000),
                                rng.integers(95000, 100000)])
        t1[i] = rng.poisson(3) + 1; t24[i] = t1[i] + rng.poisson(4)
        txn_type[i] = "P2P"; recv[i] = "individual"; complaints[i] = rng.poisson(1.5)
    else:         # phishing QR / remark based
        txn_type[i] = rng.choice(["QR", "P2P"]); recv[i] = "unknown_vpa"
        complaints[i] = rng.poisson(4)
        remark[i] = rng.choice(SUSPICIOUS) if rng.random() < .9 else ""
        amount[i] = np.clip(round(sender_avg[i] * rng.uniform(1, 5)), 1, 99999)

# keep numbers consistent after overwriting
balance = np.maximum(balance, amount)
t24 = np.maximum(t24, t1)

# recompute hour in the timestamp after fraud overrides
ts = (pd.Timestamp("2026-07-01") + pd.to_timedelta(day, "D") + pd.to_timedelta(hour, "h")
      + pd.to_timedelta(minute, "m") + pd.to_timedelta(second, "s"))

df = pd.DataFrame({
    "transaction_id": [f"UPI{100000000000 + i}" for i in range(N)],
    "timestamp": ts,
    "sender_id": [f"S{x:04d}" for x in rng.integers(1, 4001, N)],
    "amount": amount,
    "txn_type": txn_type,
    "receiver_category": recv,
    "remark": remark,
    "sender_avg_amount": sender_avg,
    "balance_before": balance,
    "account_age_days": account_age,
    "txns_last_1h": t1,
    "txns_last_24h": t24,
    "receiver_complaints": complaints,
    "is_fraud": is_fraud,
})

# ---------- 3. add real-world mess ----------
for col, rate in [("sender_avg_amount", .02), ("account_age_days", .015), ("receiver_complaints", .02)]:
    df.loc[rng.random(N) < rate, col] = np.nan                 # missing values
df.loc[rng.random(N) < .03, "remark"] = np.nan
mess = rng.random(N) < .01                                      # inconsistent text
df.loc[mess, "txn_type"] = df.loc[mess, "txn_type"].str.lower() + " "
bad = rng.choice(N, 15, replace=False)
df.loc[bad, "amount"] = -df.loc[bad, "amount"]                  # impossible negative amounts
df = pd.concat([df, df.sample(80, random_state=1)], ignore_index=True)   # duplicate rows
df = df.sample(frac=1, random_state=7).reset_index(drop=True)

df.to_csv("data/upi_transactions_raw.csv", index=False)
print(f"Saved {len(df)} rows -> data/upi_transactions_raw.csv")
print(df["is_fraud"].value_counts().rename({0: "legit", 1: "fraud"}))
print(df.head())
