"""
STEP 5 - EXPORT MODELS TO THE WEB PAGE
--------------------------------------
Browsers cannot load .joblib files, so we copy the learned numbers (tree splits,
leaf values, regression weights) into web/model.json. web/engine.js then runs
the SAME predictions in JavaScript. Finally everything is packed into one file:
web/index.html (works offline, just double-click it).

Also writes web/parity_cases.json so web/test_parity.js can prove JS == Python.
"""
import json
import joblib
import numpy as np
import pandas as pd
from upishield_common import FEATURES, extract_features, rule_layer, final_decision

NAMES = ["Logistic Regression", "Decision Tree", "Random Forest", "Gradient Boosting"]
pipes = {n: joblib.load(f"models/{n.lower().replace(' ', '_')}.joblib") for n in NAMES}
R = 6


def tree_json(t, leaf):
    tr = t.tree_
    f = np.where(tr.children_left == -1, -1, tr.feature)
    return {"l": tr.children_left.tolist(), "r": tr.children_right.tolist(), "f": f.tolist(),
            "t": [round(float(x), R) for x in tr.threshold], "v": [round(float(leaf(tr, i)), R) for i in range(tr.node_count)]}


def prob_leaf(tr, i):
    v = tr.value[i, 0]
    return v[1] / v.sum()


def value_leaf(tr, i):
    return tr.value[i, 0, 0]


models = {}
lr = pipes["Logistic Regression"]
models["Logistic Regression"] = {"type": "lr", "coef": lr.named_steps["model"].coef_[0].round(8).tolist(),
                                 "intercept": float(lr.named_steps["model"].intercept_[0]),
                                 "mean": lr.named_steps["scaler"].mean_.round(8).tolist(),
                                 "scale": lr.named_steps["scaler"].scale_.round(8).tolist()}
models["Decision Tree"] = {"type": "tree", "tree": tree_json(pipes["Decision Tree"].named_steps["model"], prob_leaf)}
models["Random Forest"] = {"type": "rf", "trees": [tree_json(t, prob_leaf)
                           for t in pipes["Random Forest"].named_steps["model"].estimators_]}
gb = pipes["Gradient Boosting"].named_steps["model"]
trees = [e[0] for e in gb.estimators_]
sample = np.zeros((1, len(FEATURES)))
init_raw = float(gb.decision_function(sample)[0] - gb.learning_rate * sum(t.predict(sample)[0] for t in trees))
models["Gradient Boosting"] = {"type": "gb", "lr": gb.learning_rate, "init": init_raw,
                               "trees": [tree_json(t, value_leaf) for t in trees]}

metrics = json.load(open("results/metrics.json"))
json.dump({"features": FEATURES, "models": models, "best": metrics["best_model"], "metrics": metrics},
          open("web/model.json", "w"), separators=(",", ":"))

# ---- parity cases: 400 random cleaned transactions + Python's answers ----
clean = pd.read_csv("data/upi_transactions_clean.csv").sample(400, random_state=3).reset_index(drop=True)
F = extract_features(clean)
imputed = F.fillna(F.median())          # the web form never has blanks
rule_lvl, _ = rule_layer(imputed)
probs = {n: pipes[n].predict_proba(F)[:, 1] for n in NAMES}
cases = []
for i, row in clean.iterrows():
    if F.iloc[i].isna().any():
        continue
    cases.append({
        "input": {"amount": row.amount, "hour": int(row.hour), "dow": int(row.day_of_week),
                  "txn_type": row.txn_type, "receiver_category": row.receiver_category,
                  "remark": row.remark if isinstance(row.remark, str) else "",
                  "sender_avg_amount": row.sender_avg_amount, "balance_before": row.balance_before,
                  "account_age_days": row.account_age_days, "txns_last_1h": int(row.txns_last_1h),
                  "txns_last_24h": int(row.txns_last_24h), "receiver_complaints": row.receiver_complaints},
        "proba": {n: float(probs[n][i]) for n in NAMES},
        "rule_level": int(rule_lvl[i]),
        "final": int(final_decision(rule_lvl[i:i + 1], probs["Random Forest"][i:i + 1])[0])})
json.dump(cases, open("web/parity_cases.json", "w"))
print(f"Exported 4 models -> web/model.json, {len(cases)} parity cases")

# ---- sample transactions for the live monitor on the web page (from the held-out TEST split) ----
from sklearn.model_selection import train_test_split
feat = pd.read_csv("data/features.csv")
_, te_idx = train_test_split(feat.index, test_size=0.2, stratify=feat["is_fraud"], random_state=42)
cl = pd.read_csv("data/upi_transactions_clean.csv").loc[te_idx]
Fte = extract_features(cl)
cl = cl[~Fte.isna().any(axis=1)]
pick = pd.concat([cl[cl.is_fraud == 1].sample(24, random_state=5), cl[cl.is_fraud == 0].sample(56, random_state=5)]).sample(frac=1, random_state=9)
samples = [{"amount": float(r.amount), "hour": int(r.hour), "dow": int(r.day_of_week), "txn_type": r.txn_type,
            "receiver_category": r.receiver_category, "remark": r.remark if isinstance(r.remark, str) else "",
            "sender_avg_amount": float(r.sender_avg_amount), "balance_before": float(r.balance_before),
            "account_age_days": int(r.account_age_days), "txns_last_1h": int(r.txns_last_1h),
            "txns_last_24h": int(r.txns_last_24h), "receiver_complaints": int(r.receiver_complaints),
            "actual": int(r.is_fraud)} for r in pick.itertuples()]
json.dump(samples, open("web/samples.json", "w"), separators=(",", ":"))
print(f"Saved {len(samples)} test-set samples -> web/samples.json")
