"""
STEP 4 - MODEL TRAINING + EVALUATION
------------------------------------
Algorithms:  1) Logistic Regression   2) Decision Tree
             3) Random Forest         4) Gradient Boosting
Fraud is only 4 % of the data, so ACCURACY ALONE IS MISLEADING (a model that says
"legit" every time is 96 % accurate!). We therefore report Precision, Recall, F1,
ROC-AUC and PR-AUC as well, and balance the classes while training.

Outputs: models/*.joblib, results/metrics.csv, results/metrics.json, results/*.png
"""
import json
import joblib
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.base import clone
from sklearn.ensemble import GradientBoostingClassifier, RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (accuracy_score, average_precision_score, classification_report,
                             confusion_matrix, f1_score, precision_recall_curve,
                             precision_score, recall_score, roc_auc_score, roc_curve)
from sklearn.model_selection import StratifiedKFold, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.tree import DecisionTreeClassifier
from sklearn.utils.class_weight import compute_sample_weight
from upishield_common import (FEATURES, BLOCK_AT, CHALLENGE_AT, extract_features,
                              final_decision, rule_layer)

SEED = 42
df = pd.read_csv("data/features.csv")
X, y = df[FEATURES], df["is_fraud"]

# 80 % train / 20 % test, keeping the same fraud ratio in both (stratify)
X_tr, X_te, y_tr, y_te = train_test_split(X, y, test_size=0.2, stratify=y, random_state=SEED)
print(f"Train {len(X_tr)} rows ({y_tr.sum()} fraud) | Test {len(X_te)} rows ({y_te.sum()} fraud)")

impute = ("imputer", SimpleImputer(strategy="median"))     # fitted on training data only
models = {
    "Logistic Regression": Pipeline([impute, ("scaler", StandardScaler()),
                                     ("model", LogisticRegression(max_iter=2000, class_weight="balanced"))]),
    "Decision Tree": Pipeline([impute, ("model", DecisionTreeClassifier(
        max_depth=8, min_samples_leaf=10, class_weight="balanced", random_state=SEED))]),
    "Random Forest": Pipeline([impute, ("model", RandomForestClassifier(
        n_estimators=60, max_depth=8, min_samples_leaf=5, class_weight="balanced_subsample",
        n_jobs=-1, random_state=SEED))]),
    "Gradient Boosting": Pipeline([impute, ("model", GradientBoostingClassifier(
        n_estimators=80, max_depth=3, learning_rate=0.1, random_state=SEED))]),
}


def fit(pipe, X_, y_):
    """Fit one pipeline. Gradient Boosting has no class_weight, so pass sample weights."""
    if isinstance(pipe.named_steps["model"], GradientBoostingClassifier):
        pipe.fit(X_, y_, model__sample_weight=compute_sample_weight("balanced", y_))
    else:
        pipe.fit(X_, y_)
    return pipe


# ---- 5-fold cross validation on the TRAINING set (used to choose the best model) ----
skf = StratifiedKFold(5, shuffle=True, random_state=SEED)
cv_rows = {}
for name, pipe in models.items():
    f1s, aps = [], []
    for a, b in skf.split(X_tr, y_tr):
        m = fit(clone(pipe), X_tr.iloc[a], y_tr.iloc[a])
        p = m.predict_proba(X_tr.iloc[b])[:, 1]
        f1s.append(f1_score(y_tr.iloc[b], p >= 0.5))
        aps.append(average_precision_score(y_tr.iloc[b], p))
    cv_rows[name] = (np.mean(f1s), np.mean(aps))
    print(f"CV  {name:20s} F1={np.mean(f1s):.3f}  PR-AUC={np.mean(aps):.3f}")

# ---- final training + test-set evaluation ----
rows, probas = [], {}
for name, pipe in models.items():
    fit(pipe, X_tr, y_tr)
    p = pipe.predict_proba(X_te)[:, 1]
    pred = (p >= 0.5).astype(int)
    probas[name] = p
    tn, fp, fn, tp = confusion_matrix(y_te, pred).ravel()
    rows.append(dict(Model=name,
                     Accuracy=accuracy_score(y_te, pred), Precision=precision_score(y_te, pred),
                     Recall=recall_score(y_te, pred), F1=f1_score(y_te, pred),
                     ROC_AUC=roc_auc_score(y_te, p), PR_AUC=average_precision_score(y_te, p),
                     TN=tn, FP=fp, FN=fn, TP=tp,
                     CV_F1=cv_rows[name][0], CV_PR_AUC=cv_rows[name][1]))
    joblib.dump(pipe, f"models/{name.lower().replace(' ', '_')}.joblib")
    print(f"\n=== {name} ===")
    print(classification_report(y_te, pred, target_names=["legit", "fraud"], digits=3))

res = pd.DataFrame(rows).round(4)
best = res.sort_values("CV_F1", ascending=False).iloc[0]["Model"]   # chosen WITHOUT looking at test
print("\n", res[["Model", "Accuracy", "Precision", "Recall", "F1", "ROC_AUC", "PR_AUC"]].to_string(index=False))
print(f"\nBEST MODEL (highest cross-validated F1): {best}")
res.to_csv("results/metrics.csv", index=False)

# ---- Layer 1 + 2 + 3 together (the full "multi-layer" UPIShield system) ----
clean = pd.read_csv("data/upi_transactions_clean.csv")
F_all = extract_features(clean)
F_te = F_all.loc[X_te.index].copy()
rule_lvl, _ = rule_layer(F_te)
dec = final_decision(rule_lvl, probas[best])
legit, fraud = (y_te.values == 0), (y_te.values == 1)
layered = {
    "fraud_blocked_pct": float((dec[fraud] == 2).mean() * 100),
    "fraud_verified_pct": float((dec[fraud] == 1).mean() * 100),
    "fraud_allowed_pct": float((dec[fraud] == 0).mean() * 100),
    "legit_allowed_pct": float((dec[legit] == 0).mean() * 100),
    "legit_verified_pct": float((dec[legit] == 1).mean() * 100),
    "legit_blocked_pct": float((dec[legit] == 2).mean() * 100),
    "rules_only_fraud_caught_pct": float((rule_lvl[fraud] > 0).mean() * 100),
    "rules_only_legit_flagged_pct": float((rule_lvl[legit] > 0).mean() * 100),
}
print("\nMulti-layer system on the test set:", json.dumps(layered, indent=1))

json.dump({"best_model": best, "models": res.to_dict("records"), "layered": layered,
           "train_rows": int(len(X_tr)), "test_rows": int(len(X_te)),
           "test_fraud": int(y_te.sum()), "thresholds": {"challenge": CHALLENGE_AT, "block": BLOCK_AT}},
          open("results/metrics.json", "w"), indent=1)

# ---------------------------- charts ----------------------------
C = ["#257de0", "#f47230", "#00b894", "#f2a600"]       # categorical slots 1-4 (validated palette)
INK, SUB, GRID = "#191919", "#666666", "#e7e7e7"
plt.rcParams.update({"font.family": "DejaVu Sans", "axes.edgecolor": "#c2c2c2",
                     "axes.labelcolor": SUB, "xtick.color": SUB, "ytick.color": SUB,
                     "axes.spines.top": False, "axes.spines.right": False})
names = list(models)

# 1. metric comparison (grouped bars)
fig, ax = plt.subplots(figsize=(9, 4.6))
metrics = ["Precision", "Recall", "F1"]
w = 0.26
for j, m in enumerate(metrics):
    vals = res.set_index("Model").loc[names, m].values
    bars = ax.bar(np.arange(4) + (j - 1) * (w + 0.02), vals, w, color=C[j], label=m)
    for b, v in zip(bars, vals):
        ax.text(b.get_x() + b.get_width() / 2, v + .015, f"{v:.2f}", ha="center", fontsize=8, color=INK)
ax.set_xticks(range(4)); ax.set_xticklabels(names); ax.set_ylim(0, 1.1)
ax.yaxis.grid(True, color=GRID); ax.set_axisbelow(True)
ax.set_title("Fraud-class performance on the test set", loc="left", color=INK, fontsize=12)
ax.legend(frameon=False, ncol=3, loc="upper right")
fig.tight_layout(); fig.savefig("results/model_comparison.png", dpi=160); plt.close(fig)

# 2. ROC + precision-recall curves
fig, axs = plt.subplots(1, 2, figsize=(11, 4.6))
for n, c in zip(names, C):
    fpr, tpr, _ = roc_curve(y_te, probas[n]); axs[0].plot(fpr, tpr, color=c, lw=2, label=n)
    pr, rc, _ = precision_recall_curve(y_te, probas[n]); axs[1].plot(rc, pr, color=c, lw=2, label=n)
axs[0].plot([0, 1], [0, 1], color="#c2c2c2", lw=1, ls="--")
axs[0].set(xlabel="False positive rate", ylabel="True positive rate"); axs[0].set_title("ROC curve", loc="left", color=INK)
axs[1].set(xlabel="Recall", ylabel="Precision"); axs[1].set_title("Precision-Recall curve", loc="left", color=INK)
for a in axs:
    a.yaxis.grid(True, color=GRID); a.set_axisbelow(True); a.legend(frameon=False, loc="lower right" if a is axs[0] else "lower left")
fig.tight_layout(); fig.savefig("results/roc_pr_curves.png", dpi=160); plt.close(fig)

# 3. confusion matrices (one blue ramp)
fig, axs = plt.subplots(1, 4, figsize=(13, 3.6))
for a, n in zip(axs, names):
    cm = confusion_matrix(y_te, (probas[n] >= .5).astype(int))
    a.imshow(cm, cmap=matplotlib.colors.LinearSegmentedColormap.from_list("b", ["#ffffff", "#2370cd"]), norm=matplotlib.colors.LogNorm(vmin=1, vmax=cm.max()))
    for (i, j), v in np.ndenumerate(cm):
        a.text(j, i, f"{v}", ha="center", va="center", fontsize=12, color="#ffffff" if v > 300 else INK)
    a.set_xticks([0, 1]); a.set_xticklabels(["legit", "fraud"]); a.set_yticks([0, 1]); a.set_yticklabels(["legit", "fraud"])
    a.set_xlabel("Predicted"); a.set_ylabel("Actual"); a.set_title(n, color=INK, fontsize=10)
    for s in a.spines.values(): s.set_visible(False)
fig.tight_layout(); fig.savefig("results/confusion_matrices.png", dpi=160); plt.close(fig)

# 4. feature importance (Random Forest)
imp = pd.Series(models["Random Forest"].named_steps["model"].feature_importances_, index=FEATURES).sort_values().tail(12)
fig, ax = plt.subplots(figsize=(8, 4.6))
ax.barh(imp.index, imp.values, color=C[0], height=.6)
for i, v in enumerate(imp.values): ax.text(v + .003, i, f"{v:.3f}", va="center", fontsize=8, color=INK)
ax.set_title("Top 12 features - Random Forest importance", loc="left", color=INK, fontsize=12)
ax.xaxis.grid(True, color=GRID); ax.set_axisbelow(True)
fig.tight_layout(); fig.savefig("results/feature_importance.png", dpi=160); plt.close(fig)
print("\nCharts saved in results/")
