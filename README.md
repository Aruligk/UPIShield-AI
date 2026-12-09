# UPIShield AI – Intelligent Multi-Layer UPI Fraud Detection and Prevention System

## How to run
```
pip install pandas numpy scikit-learn matplotlib joblib
python 01_collect_data.py        # STEP 1  data collection
python 02_preprocess.py          # STEP 2  cleaning / preprocessing
python 03_feature_extraction.py  # STEP 3  feature extraction
python 04_train_evaluate.py      # STEP 4  training + evaluation (4 algorithms)
python 05_export_web_model.py    # STEP 5  export trained models for the web page
python 06_build_web_page.py      # STEP 6  builds web/index.html
node web/test_parity.js          # optional: proves web page == Python results
```
Then double-click **web/index.html** to test transactions (works offline).

## The big idea (multi-layer)
| Layer | What it does |
|---|---|
| 1 – Rule engine | Fast expert rules (e.g. receiver reported 5+ times → block) |
| 2 – ML models | Learns fraud patterns from data → fraud probability 0–100 % |
| 3 – Decision | Stricter of Layer 1 and Layer 2: **ALLOW** (<35 %), **VERIFY** (35–70 %), **BLOCK** (≥70 %) |

## Step by step
**1. Data collection** – Real UPI fraud data is private, so `01_collect_data.py` simulates 25,000 transactions
(4 % fraud). Fraud rows follow 5 real scam patterns: collect-request scam, mule/new account, account takeover
(drain at night), structuring (just-under-limit amounts), phishing QR/remark. Missing values, duplicates, negative
amounts and messy text are added on purpose so preprocessing has real work.

**2. Preprocessing** – remove duplicates (80), remove impossible amounts (15), fix text case/spaces, empty remark → "",
split the timestamp into hour and day-of-week. Missing numbers are filled with the **median** inside the model
pipeline, using training data only (this avoids *data leakage*).

**3. Feature extraction** – 25 numeric features, e.g. `amount_to_avg_ratio` (amount ÷ sender's usual amount),
`amount_to_balance_ratio`, `is_night`, `velocity_ratio`, `suspicious_remark` (scam words like "refund", "KYC", "lottery"),
`near_limit_amount`, `receiver_complaints`, and one-hot columns for transaction type and receiver type.

**4. Training** – 80 % train / 20 % test (stratified, so both keep 4 % fraud). Four algorithms:
Logistic Regression, Decision Tree, Random Forest, Gradient Boosting. Classes are balanced during training.
5-fold cross-validation on the training set picks the best model *without touching the test set*.

**5. Evaluation** – Accuracy, Precision, Recall, F1, ROC-AUC, PR-AUC, confusion matrix.
Accuracy alone is misleading: predicting "legit" for everything gives 96 % accuracy but catches 0 fraud.

## Results (test set: 4,997 transactions, 200 fraud)
| Model | Accuracy | Precision | Recall | F1 | ROC-AUC |
|---|---|---|---|---|---|
| Logistic Regression | 95.8 % | 49.0 % | 96.0 % | 64.9 % | 99.6 % |
| Decision Tree | 94.9 % | 43.6 % | 94.5 % | 59.7 % | 97.0 % |
| **Random Forest (best)** | **97.5 %** | **62.1 %** | 94.0 % | **74.8 %** | 99.7 % |
| Gradient Boosting | 95.8 % | 48.7 % | 96.0 % | 64.6 % | 99.7 % |

Full multi-layer system (rules + Random Forest + decision): 89 % of fraud blocked, 9.5 % sent to verification,
1.5 % missed; 94.5 % of genuine payments pass instantly, 0.8 % wrongly blocked. Rules alone catch only 53 % of fraud.

Charts are in `results/`: model_comparison, roc_pr_curves, confusion_matrices, feature_importance.

## Honest limitations (say these in your viva)
* The data is **simulated**, so scores show the pipeline works – they are not a claim about real-world UPI fraud.
* Precision is ~62 %: for every 5 alerts, about 2 are false alarms. That is why the middle "VERIFY" zone exists.
* Not used (by design): device, new-receiver, wrong-PIN-attempt and distance fields.
