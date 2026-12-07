# Environment Setup

## Create Virtual Environment


python -m venv venv
Used pycharm and python.3.11.9 version.
Install Dependencies as per the requirement and created requirements.txt and .gitignore

Generated data from generate_data.py and mock_llm.py


The supplied files were committed unmodified.

Part A – Data Cleaning and SQL, Raw Data Audit, Subscribers

| Metric | Value |
|----------|----------|
| Rows | 2,415 |
| Duplicate Rows | 15 |
| Distinct Subscriber ID | 2,400 |
| Blank Age | 99 |
| Invalid Age (outside 10–100) | 6 |
| Blank Payment Mode | 116 |
| Raw City Spellings | 22 |
| Raw Auto Renew Spellings | 6 |
| Blank Next Cycle Recharge | 516 |

### Recharges

| Metric | Value |
|----------|----------|
| Rows | 13,055 |
| Duplicate Rows | 60 |
| Distinct Recharge ID | 12,995 |
| Non-Numeric Amounts | 366 |
| Raw Status Spellings | 6 |
| Invalid Subscriber IDs | 10 |

---

## Cleaning Rules Applied

### Subscribers

| Rule | Changes |
|----------|----------|
| Removed duplicate rows | 15 rows |
| Standardized city names | 22 spellings reduced to 7 cities |
| Standardized auto_renew values | mapped to Yes / No |
| Invalid ages (<10 or >100) | converted to missing |
| Missing values | intentionally NOT imputed |

Final city counts:

| City | Count |
|----------|----------|
| Mumbai | 524 |
| Delhi | 436 |
| Chennai | 391 |
| Bengaluru | 386 |
| Hyderabad | 262 |
| Pune | 245 |
| Kolkata | 156 |

Auto Renew Counts:

| Auto Renew | Count |
|----------|----------|
| No | 1,355 |
| Yes | 1,045 |

Missing age after cleaning: 104

Missing payment_mode after cleaning: 114

Churned subscribers: 514 (21.42%)

---

### Recharges

| Rule | Changes |
|----------|----------|
| Removed duplicate rows | 60 |
| Removed orphan subscribers | 10 |
| Standardized status values | lowercase |
| amount_inr reconstruction | 364 values rebuilt |
| recharge_date | converted to datetime |

Final status counts:

| Status | Count |
|----------|----------|
| success | 11,442 |
| failed | 1,422 |
| pending | 121 |

Total successful recharge amount:

INR 6,457,573

---

## Clean Outputs

Generated files:

```text
data/clean/subscribers.csv
data/clean/recharges.csv
data/clean/plans.csv
```

No missing values were imputed during Part A.

This is intentional because all imputation is performed inside Part B pipelines after train/validation/test splitting to prevent data leakage.

---

## Database

SQLite database:

```text
data/tataplay.db
```

Tables:

```
subscribers
recharges
plans
```

Queries stored in:

```
sql/queries.sql
```
Results:
      plan_name  total_revenue  avg_revenue  subscribers
0         Basic       782554.0   326.608514          493
1    Basic Lite       334329.0   224.834566          298
2       Premium      1471199.0   860.350292          339
3  Premium Plus      1262398.0  1075.296422          228
4      Standard      1323622.0   492.602159          559
5   Standard HD      1283471.0   645.609155          407

    subscriber_id       city  ...  next_cycle_recharge_inr  churned
0        TP01847     Mumbai  ...                   910.29        0
1        TP01369     Mumbai  ...                      NaN        1
2        TP00878     Mumbai  ...                      NaN        1
3        TP00430      Delhi  ...                   563.38        0
4        TP00073       Pune  ...                      NaN        1
..           ...        ...  ...                      ...      ...
71       TP01629  Hyderabad  ...                      NaN        1
72       TP00644    Chennai  ...                   400.76        0
73       TP01134      Delhi  ...                   677.45        0
74       TP01486    Chennai  ...                      NaN        1
75       TP02029    Chennai  ...                      NaN        1

[76 rows x 17 columns]
           city subscriber_id  total_amount  rank_num  dense_rank_num  row_num
0     Bengaluru       TP00106        6876.0         1               1        1
1     Bengaluru       TP00126        6876.0         1               1        2
2     Bengaluru       TP00552        6876.0         1               1        3
3     Bengaluru       TP01173        6876.0         1               1        4
4     Bengaluru       TP01287        6876.0         1               1        5
...         ...           ...           ...       ...             ...      ...
2319       Pune       TP00506         498.0       233              69      233
2320       Pune       TP01261         498.0       233              69      234
2321       Pune       TP00167         496.0       235              70      235
2322       Pune       TP01501         449.0       236              71      236
2323       Pune       TP00701         248.0       237              72      237

[2324 rows x 6 columns]
  recharge_id        recharge_date  amount_inr  running_total
0     R000053  2025-10-15 00:00:00       498.0          498.0
1     R000055  2025-12-15 00:00:00       498.0          996.0
2     R000056  2026-01-15 00:00:00       498.0         1494.0
3     R000057  2026-02-15 00:00:00       498.0         1992.0
4     R000058  2026-03-13 00:00:00       498.0         2490.0
'''

'''
---

# Part B – Churn Prediction

## Problem Framing
### Five Framing Questions

| Question | Answer |
|----------|----------|
| What decision does the prediction drive? | Whether a subscriber should receive a retention offer before the next billing cycle to reduce churn risk. |
| Who acts and what do they do differently? | The retention team acts on the predictions. Subscribers predicted to churn receive targeted offers, discounts, or retention interventions, while low-risk subscribers receive no retention action. |
| What is the exact target column? | `churned` |
| Is the target a number, category, or absent? | Category (Binary Classification: 0 = Not Churned, 1 = Churned) |
| What does a wrong prediction cost? | False Negative (miss a subscriber who churns): INR 1,200 lost revenue. False Positive (offer a retention deal to a subscriber who would have stayed): INR 300 retention cost. |

### Class Balance

| Class | Count | Percentage |
|----------|----------:|----------:|
| Churned (`churned = 1`) | 514 | 21.42% |
| Not Churned (`churned = 0`) | 1,886 | 78.58% |
| Total Subscribers | 2,400 | 100.00% |

Churn Rate Calculation:

```text {preview="false"}
514 / 2400 × 100 = 21.42%
```

### Business Implication

The cost of missing an actual churner (INR 1,200) is four times higher than the cost of unnecessarily offering a retention incentive (INR 300). Therefore, the model should prioritize identifying as many true churners as possible, even if it results in some additional retention offers.
| Question | Answer |
|----------|----------|
| Business Decision | Which subscribers should receive retention offers |
| Actor | Retention team |
| Target Column | churned |
| Problem Type | Binary Classification |
| Cost of False Negative | INR 1,200 |
| Cost of False Positive | INR 300 |

Class Balance:

| Class | Count |
|----------|----------|
| Churned | 514 |
| Not Churned | 1,886 |

Churn Rate:

21.42%

---

## Feature Engineering

Added recharge features:

- n_success_6m
- n_failed_6m
- recency_days

Missing recency_days:

76 subscribers

---

## Dataset Split

| Set | Rows | Churners |
|----------|----------|----------|
| Train | 1,440 | 308 |
| Validation | 480 | 103 |
| Test | 480 | 103 |

Purpose:

- Train: model fitting
- Validation: model selection and threshold tuning
- Test: final evaluation only

The test set was not used during preprocessing, model tuning, feature selection, threshold selection, or model choice.

---

## Leakage Experiment

Leakage Columns:

- closure_request_logged
- next_cycle_recharge_inr

Results:

| Model | Accuracy | Churn F1 |
|----------|----------|----------|
| With Leakage | 0.983 | 0.961 |
| Without Leakage | ~0.82 | ~0.51 |

These columns contain future information unavailable at prediction time and therefore cannot be used in production.

---

## Preprocessing

Numeric:

- Median Imputation
- StandardScaler

Categorical:

- Most Frequent Imputation
- OneHotEncoder(handle_unknown="ignore")

Results:

| Metric | Value |
|----------|----------|
| Output Columns | 31 |
| Learned Median Age | 38 |
| Scaler Mean Tenure | 22.65 |
| Full Data Mean Tenure | 22.46 |

No missing values remain after transformation.

---

## Model Selection

### Logistic Regression

Best C:

100

Validation:

- Accuracy: 0.833
- Precision: 0.646
- Recall: 0.495
- F1: 0.560

### Random Forest

Best Parameters:

- max_depth = 8
- max_features = 5
- n_estimators = 100

Validation F1:

0.51

---

## Threshold Selection

Validation Cost:

| Model | Threshold | Cost |
|----------|----------|----------|
| Logistic Regression | 0.20 | INR 56,400 |
| Random Forest | 0.30 | INR 51,900 |

Selected Model:

Random Forest

Reason:

Lowest validation-set business cost while maintaining strong recall.

---

## Test Performance

[Insert your actual confusion matrix and metrics]

---

## Feature Importance

Top Random Forest Features:

1. support_calls_90d
2. recency_days
3. tenure_months
4. ...
5. ...

Logistic Regression Signs:

- support_calls_90d → positive
- tenure_months → negative
- n_failed_6m → positive

---

## Saved Outputs

```text
outputs/churn_model.joblib
outputs/test_scores.csv
```

---

# Part C – Segmentation and Revenue at Risk

## K-Means

Chosen K:

[3 / 4 / 5]

Reasons:

- Elbow curve
- Silhouette scores
- Business interpretability

## Segment Profiles

[Insert final segment tables]

Cluster labels are identifiers only and do not represent a ranking.

---

## Spend Prediction

Models:

- Linear Regression
- Ridge
- Lasso

Best Ridge Alpha:

0.01

Best Lasso Alpha:

0.1

---

## Revenue at Risk

Generated:

```text
outputs/retention_priority.csv
```

Top 15 subscribers were ranked by:

revenue_at_risk_inr = churn_probability × predicted_next_recharge_inr

This list is built from test-set subscribers whose outcomes are already known. It illustrates the prioritisation method and is not a forward-looking evaluation.

---

# Part D – Support Copilot

## LLM Client

Features:

- Retry on HTTP 429
- Exponential backoff
- Explicit handling of 400 / 401 / 404
- finish_reason detection
- Live mode controlled entirely through environment variables

Environment Variables:

```text
LLM_MODE=live
LLM_URL=<endpoint>
LLM_API_KEY=<key>
```

No API key is stored in source code.

---

## Ticket Classification

Results:

| Prompt Type | Valid Labels | Accuracy |
|----------|----------|----------|
| Weak | 0 | 0 |
| Zero Shot | 146 | 84.25% |
| Few Shot | 146 | 97.26% |

Output:

```text
outputs/ticket_classification.csv
```

---

## Ticket Extraction

Output:

```text
outputs/ticket_extractions.jsonl
```

Results:

- 118 valid first attempt
- 28 valid after retry
- 4 manual review

---

## Retrieval-Augmented Generation

Embedding Model:

all-MiniLM-L6-v2

Results:

- Top-3 Retrieval: 12/12
- Top-1 Retrieval: 12/12

Threshold:

0.32

Output:

```text
outputs/rag_eval.csv
```

---

## Retention Briefs

Output:

```text
outputs/retention_briefs.jsonl
```

Business Rules Applied:

| Condition | Offer |
|----------|----------|
| High risk + 3+ failed recharges | Auto-renew setup call + 7 day extension |
| High risk + tenure ≥12 months | 15% loyalty discount |
| High risk + tenure <12 months | Free add-on pack (2 months) |
| Medium / Low risk | No offer |

Source:

retention_offers_policy.txt

---

# Limitations and Next Steps

1. This project uses synthetic data rather than production subscriber data.
2. Churn predictions are based on a single snapshot date and limited historical information.
3. The mock LLM is deterministic and does not represent the behaviour of a real production LLM.
4. The retention priority list is generated from subscribers whose outcomes are already known in the test set.
5. The retrieval threshold margin is narrow and may vary slightly across embedding library versions.
6. The clustering model uses only three behavioural features and may miss additional segmentation opportunities.