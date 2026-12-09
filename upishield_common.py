"""
Shared code for UPIShield AI.

Layer 1  -> rule engine            (rule_layer)
Layer 2  -> machine-learning model (trained in 04_train_evaluate.py)
Layer 3  -> final decision         (final_decision)

The SAME logic is re-implemented in web/engine.js so the web page behaves
exactly like this Python code.
"""
import numpy as np
import pandas as pd

UPI_LIMIT = 100000
SUSPICIOUS_WORDS = ["refund", "cashback", "kyc", "lottery", "prize", "otp",
                    "urgent", "reward", "verify", "pin", "customer care"]
TXN_TYPES = ["P2P", "P2M", "QR", "BILL", "COLLECT"]
RECEIVER_CATS = ["merchant", "individual", "utility", "unknown_vpa"]

# Decision thresholds for Layer 3 (fraud probability from the ML model)
CHALLENGE_AT = 0.35   # ask for extra verification
BLOCK_AT = 0.70       # block the payment

FEATURES = (
    ["amount", "log_amount", "amount_to_avg_ratio", "amount_to_balance_ratio",
     "is_round_amount", "near_limit_amount", "hour", "is_night", "is_weekend",
     "account_age_days", "is_new_account", "txns_last_1h", "txns_last_24h",
     "velocity_ratio", "receiver_complaints", "suspicious_remark"]
    + [f"type_{t}" for t in TXN_TYPES]
    + [f"recv_{c}" for c in RECEIVER_CATS]
)


def has_suspicious_word(text):
    t = str(text).lower()
    return int(any(w in t for w in SUSPICIOUS_WORDS))


def extract_features(df):
    """Turn cleaned raw transactions into numeric model features (STEP 3)."""
    f = pd.DataFrame(index=df.index)
    amt = df["amount"]
    f["amount"] = amt
    f["log_amount"] = np.log1p(amt)
    f["amount_to_avg_ratio"] = (amt / df["sender_avg_amount"]).clip(upper=50)
    f["amount_to_balance_ratio"] = (amt / df["balance_before"]).clip(upper=1)
    f["is_round_amount"] = (amt % 100 == 0).astype(int)
    f["near_limit_amount"] = (((amt >= 9500) & (amt < 10000)) |
                              ((amt >= 49000) & (amt < 50000)) |
                              ((amt >= 95000) & (amt < 100000))).astype(int)
    f["hour"] = df["hour"]
    f["is_night"] = (df["hour"] < 6).astype(int)
    f["is_weekend"] = (df["day_of_week"] >= 5).astype(int)   # Mon=0 ... Sun=6
    f["account_age_days"] = df["account_age_days"]
    f["is_new_account"] = (df["account_age_days"] < 30).astype(int)
    f["txns_last_1h"] = df["txns_last_1h"]
    f["txns_last_24h"] = df["txns_last_24h"]
    f["velocity_ratio"] = df["txns_last_1h"] / (df["txns_last_24h"] + 1)
    f["receiver_complaints"] = df["receiver_complaints"]
    f["suspicious_remark"] = df["remark"].apply(has_suspicious_word)
    for t in TXN_TYPES:
        f[f"type_{t}"] = (df["txn_type"] == t).astype(int)
    for c in RECEIVER_CATS:
        f[f"recv_{c}"] = (df["receiver_category"] == c).astype(int)
    return f[FEATURES]


def rule_layer(f):
    """Layer 1: simple expert rules. Returns level (0 ok, 1 challenge, 2 block)."""
    level = np.zeros(len(f), dtype=int)
    reasons = [[] for _ in range(len(f))]

    def apply(mask, lvl, text):
        for i in np.where(mask.values)[0]:
            level[i] = max(level[i], lvl)
            reasons[i].append(text)

    apply(f["receiver_complaints"] >= 5, 2, "Receiver reported by 5+ users")
    apply((f["type_COLLECT"] == 1) & (f["suspicious_remark"] == 1), 2,
          "Collect request with scam-like remark")
    apply((f["amount_to_balance_ratio"] >= 0.95) & (f["is_night"] == 1), 1,
          "Night-time account drain (95%+ of balance)")
    apply(f["txns_last_1h"] >= 6, 1, "Too many transactions in 1 hour")
    apply((f["near_limit_amount"] == 1) & (f["txns_last_1h"] >= 3), 1,
          "Repeated near-limit amounts")
    apply((f["account_age_days"] < 7) & (f["amount"] >= 20000), 1,
          "Brand-new account sending a large amount")
    return level, reasons


def final_decision(rule_level, proba):
    """Layer 3: combine rules + ML. 0=ALLOW, 1=VERIFY (OTP/PIN), 2=BLOCK."""
    ml_level = np.where(proba >= BLOCK_AT, 2, np.where(proba >= CHALLENGE_AT, 1, 0))
    return np.maximum(rule_level, ml_level)
