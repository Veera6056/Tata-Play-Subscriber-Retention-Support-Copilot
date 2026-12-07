import pandas as pd
import numpy as np
import os
import joblib
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.ensemble import RandomForestClassifier
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (accuracy_score, precision_score, recall_score, f1_score, confusion_matrix)
from sklearn.tree import DecisionTreeClassifier
from sklearn.model_selection import GridSearchCV, StratifiedKFold
from features import build_recharge_features

def calculate_cost(y_true, y_pred):

    tn, fp, fn, tp = confusion_matrix(y_true, y_pred).ravel()
    cost = (1200 * fn) + (300 * fp)
    return cost, tn, fp, fn, tp

def find_best_threshold(model, X_valid, y_valid):

    probs = model.predict_proba(X_valid)[:,1]
    results = []

    for threshold in thresholds:
        pred = (probs >= threshold).astype(int)
        cost, tn, fp, fn, tp = calculate_cost(y_valid, pred)
        results.append([threshold, cost, tn, fp, fn, tp])

    results = pd.DataFrame(results, columns=["threshold", "cost", "tn", "fp", "fn", "tp"])
    best_row = results.loc[results["cost"].idxmin()]

    return results, best_row

def evaluate_model(model, threshold, X_test, y_test):

    probs = model.predict_proba(X_test)[:,1]
    pred = (probs >= threshold).astype(int)

    cost, tn, fp, fn, tp = calculate_cost(y_test, pred)
    precision = precision_score(y_test, pred)
    recall = recall_score(y_test, pred)
    f1 = f1_score(y_test, pred)

    return {"TN": tn, "FP": fp, "FN": fn, "TP": tp, "Precision": precision, "Recall": recall,
        "F1": f1, "Cost": cost}


subscribers_new = pd.read_csv("data//clean//subscribers.csv")
recharges_new = pd.read_csv("data//clean//recharges.csv")
snapshot_date = pd.Timestamp("2026-03-31")
recharges_new["recharge_date"] = pd.to_datetime(recharges_new["recharge_date"],errors="coerce")
# Successful recharges
success = recharges_new[recharges_new["status"] == "success"]

# Failed recharges
failed = recharges_new[recharges_new["status"] == "failed"]

# n_success_6m
success_count = (success.groupby("subscriber_id").size().reset_index(name="n_success_6m"))

# n_failed_6m
failed_count = (failed.groupby("subscriber_id").size().reset_index(name="n_failed_6m"))

# last successful recharge date

last_success = (
    success.groupby("subscriber_id")["recharge_date"]
    .max()
    .reset_index(name="last_success_date")
)

last_success["recency_days"] = (
    snapshot_date - last_success["last_success_date"]
).dt.days

# merge features into subscriber table
'''model_df = subscribers_new.copy()

model_df = model_df.merge(success_count, on="subscriber_id", how="left")

model_df = model_df.merge(failed_count, on="subscriber_id", how="left")

model_df = model_df.merge(last_success[["subscriber_id","recency_days"]], on="subscriber_id", how="left")

# fill count columns only
model_df["n_success_6m"] = (model_df["n_success_6m"].fillna(0).astype(int))

model_df["n_failed_6m"] = (model_df["n_failed_6m"].fillna(0).astype(int))'''

model_df = build_recharge_features(subscribers_new, recharges_new)

print("Missing recency_days:", model_df["recency_days"].isna().sum())

numeric_features = [
    "tenure_months",
    "age",
    "add_on_count",
    "monthly_recharge_inr",
    "hours_watched_per_week",
    "hd_hours_per_week",
    "sports_hours_per_week",
    "channels_watched",
    "support_calls_90d",
    "n_success_6m",
    "n_failed_6m",
    "recency_days"
]

categorical_features = [
    "city",
    "plan_id",
    "payment_mode",
    "auto_renew"
]

target = "churned"

from sklearn.model_selection import train_test_split

X = model_df[
    numeric_features +
    categorical_features
]

y = model_df[target]

# Test split (20%)
X_temp, X_test, y_temp, y_test = train_test_split(X, y, test_size=0.20, stratify=y, random_state=42)

# Validation split (25% of remainder)
X_train, X_valid, y_train, y_valid = train_test_split(X_temp, y_temp, test_size=0.25, stratify=y_temp,
    random_state=42)

print(len(X_train))
print(len(X_valid))
print(len(X_test))

print(sum(y_train))
print(sum(y_valid))
print(sum(y_test))

preprocessor = ColumnTransformer(
    transformers=[
        (
            "num",
            Pipeline([
                ("imputer", SimpleImputer(strategy="median"))
            ]),
            numeric_features
        ),
        (
            "cat",
            Pipeline([
                ("imputer",
                 SimpleImputer(strategy="most_frequent")),
                ("onehot",
                 OneHotEncoder(handle_unknown="ignore"))
            ]),
            categorical_features
        )
    ]
)

model_no_leak = Pipeline([
    ("prep", preprocessor),
    (
        "rf",
        RandomForestClassifier(
            n_estimators=100,
            random_state=42
        )
    )
])

model_no_leak.fit(X_train, y_train)

pred = model_no_leak.predict(X_valid)

print("Accuracy:", accuracy_score(y_valid, pred))

print("F1:", f1_score(y_valid, pred))

numeric_leak = numeric_features + ["next_cycle_recharge_inr"]

categorical_leak = categorical_features + ["closure_request_logged"]

X_leak = model_df[numeric_leak + categorical_leak]

X_temp, X_test, y_temp, y_test = train_test_split(X_leak, y, test_size=0.20, stratify=y, random_state=42)

X_train, X_valid, y_train, y_valid = train_test_split(X_temp, y_temp, test_size=0.25,
    stratify=y_temp, random_state=42)

preprocessor_leak = ColumnTransformer(
    transformers=[
        (
            "num",
            Pipeline([
                ("imputer",
                 SimpleImputer(strategy="median"))
            ]),
            numeric_leak
        ),
        (
            "cat",
            Pipeline([
                ("imputer",
                 SimpleImputer(strategy="most_frequent")),
                ("onehot",
                 OneHotEncoder(handle_unknown="ignore"))
            ]),
            categorical_leak
        )
    ]
)

model_leak = Pipeline([
    ("prep", preprocessor_leak),
    (
        "rf",
        RandomForestClassifier(
            n_estimators=100,
            random_state=42
        )
    )
])

model_leak.fit(X_train, y_train)

pred_leak = model_leak.predict(X_valid)

print("Accuracy:", accuracy_score(y_valid, pred_leak))
print("F1:", f1_score(y_valid, pred_leak))

numeric_transformer = Pipeline([("imputer", SimpleImputer(strategy="median")), ("scaler", StandardScaler())])

categorical_transformer = Pipeline([("imputer", SimpleImputer(strategy="most_frequent")),
    ("encoder", OneHotEncoder(handle_unknown="ignore"))])

preprocessor = ColumnTransformer([("num", numeric_transformer, numeric_features),
    ("cat", categorical_transformer, categorical_features)])

# IMPORTANT: Fit only on train data
preprocessor.fit(X_train)

X_train_transformed = preprocessor.transform(X_train)
print("Number of output columns:", X_train_transformed.shape[1])

num_imputer = preprocessor.named_transformers_["num"].named_steps["imputer"]
median_age = num_imputer.statistics_[numeric_features.index("age")]

print("Learned median age:", median_age)

scaler = preprocessor.named_transformers_["num"].named_steps["scaler"]

train_tenure_mean = scaler.mean_[numeric_features.index("tenure_months")]

print("Scaler tenure mean:", round(train_tenure_mean, 2))

full_data_mean = model_df["tenure_months"].mean()

print("Full-data tenure mean:", round(full_data_mean, 2))
print("Train-data tenure mean learned by scaler:", round(train_tenure_mean, 2))

X_train_transformed = preprocessor.transform(X_train)
if hasattr(X_train_transformed, "toarray"):
    X_train_transformed = X_train_transformed.toarray()

print("Missing values after transform:", np.isnan(X_train_transformed).sum())
print("Any missing values?", np.isnan(X_train_transformed).any())

baseline_pred = np.zeros(len(y_valid))
baseline_acc = accuracy_score(y_valid, baseline_pred)
baseline_f1 = f1_score(y_valid, baseline_pred)

print("Baseline Accuracy:", round(baseline_acc,3))
print("Baseline Churn F1:", round(baseline_f1,3))

lr_model = Pipeline([("prep", preprocessor), ("model", LogisticRegression(max_iter=1000))])
lr_model.fit(X_train, y_train)
lr_pred = lr_model.predict(X_valid)

print("Accuracy:", round(accuracy_score(y_valid, lr_pred),3))
print("Precision:", round(precision_score(y_valid, lr_pred),3))
print("Recall:", round(recall_score(y_valid, lr_pred),3))
print("F1:", round(f1_score(y_valid, lr_pred),3))

dt_model = Pipeline([("prep", preprocessor), ("model", DecisionTreeClassifier(random_state=42))])
dt_model.fit(X_train, y_train)
dt_train_pred = dt_model.predict(X_train)
dt_valid_pred = dt_model.predict(X_valid)

print("Train Accuracy:", round(accuracy_score(y_train, dt_train_pred),3))
print("Validation F1:", round(f1_score(y_valid, dt_valid_pred),3))

rf_model = Pipeline([("prep", preprocessor), ("model", RandomForestClassifier(n_estimators=100, random_state=42))])

rf_model.fit(X_train, y_train)
rf_train_pred = rf_model.predict(X_train)
rf_valid_pred = rf_model.predict(X_valid)

print("Train Accuracy:", round(accuracy_score(y_train, rf_train_pred),3))
print("Validation F1:", round(f1_score(y_valid, rf_valid_pred),3))

results = []
for depth in range(1, 11):
    model = Pipeline([
        ("prep", preprocessor),
        ("model",
         DecisionTreeClassifier(
             max_depth=depth,
             random_state=42
         ))
    ])

    model.fit(X_train, y_train)

    train_pred = model.predict(X_train)
    valid_pred = model.predict(X_valid)

    train_acc = accuracy_score(y_train, train_pred)
    valid_f1 = f1_score(y_valid, valid_pred)

    results.append([depth, round(train_acc,3), round(valid_f1,3)])

depth_results = pd.DataFrame(results,
    columns=[
        "Max_Depth",
        "Train_Accuracy",
        "Validation_F1"
    ]
)

print(depth_results)

cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
lr_pipeline = Pipeline([("prep", preprocessor), ("model", LogisticRegression(max_iter=1000))])
lr_param_grid = {"model__C": [0.01, 0.1, 1, 10, 100]}
lr_grid = GridSearchCV(
    estimator=lr_pipeline,
    param_grid=lr_param_grid,
    scoring="f1",
    cv=cv,
    n_jobs=-1
)

lr_grid.fit(X_train, y_train)

print("Best Parameters:")
print(lr_grid.best_params_)
print("\nBest CV F1:")
print(round(lr_grid.best_score_, 3))

best_idx = lr_grid.best_index_

print("CV Std Dev:", round(lr_grid.cv_results_["std_test_score"][best_idx], 3))

rf_pipeline = Pipeline([("prep", preprocessor), ("model", RandomForestClassifier(random_state=42))])
rf_param_grid = {
    "model__n_estimators": [50, 100, 150],
    "model__max_depth": [3, 4, 5, 6, 8],
    "model__max_features": [3, 4, 5]
}

rf_combinations = (3 * 5 * 3)

print("RF Parameter Combinations:", rf_combinations)
print("Total Model Fits:", rf_combinations * 5)

rf_grid = GridSearchCV(estimator=rf_pipeline, param_grid=rf_param_grid, scoring="f1", cv=cv, n_jobs=-1)
rf_grid.fit(X_train, y_train)

print("Best Parameters:")
print(rf_grid.best_params_)
print("\nBest CV F1:")
print(round(rf_grid.best_score_, 3))

best_idx = rf_grid.best_index_

print("CV Std Dev:", round(rf_grid.cv_results_["std_test_score"][best_idx], 3))

summary = pd.DataFrame({
    "Model": ["Logistic Regression", "Random Forest"],
    "Best Parameters": [str(lr_grid.best_params_), str(rf_grid.best_params_)],
    "Best Mean CV F1": [round(lr_grid.best_score_, 3), round(rf_grid.best_score_, 3)],
    "CV Std Dev": [round(lr_grid.cv_results_["std_test_score"][lr_grid.best_index_], 3),
        round(rf_grid.cv_results_["std_test_score"][rf_grid.best_index_], 3)
    ]})

print(summary)

thresholds = np.arange(0.10, 0.95, 0.05)

lr_curve, lr_best = find_best_threshold(lr_grid.best_estimator_, X_valid, y_valid)

print(lr_curve)
print("\nBest Logistic Threshold")
print(lr_best)

rf_curve, rf_best = find_best_threshold(rf_grid.best_estimator_, X_valid, y_valid)

print(rf_curve)
print("\nBest RF Threshold")
print(rf_best)

lr_results = evaluate_model(lr_grid.best_estimator_, lr_best["threshold"], X_test, y_test)

print(pd.Series(lr_results))

rf_results = evaluate_model(rf_grid.best_estimator_, rf_best["threshold"], X_test, y_test)

print(pd.Series(rf_results))

test_churners = y_test.sum()

no_action_cost = test_churners * 1200

offer_everyone_cost = (len(y_test) - test_churners) * 300

print("No Action Cost:", no_action_cost)
print("Offer Everyone Cost:", offer_everyone_cost)

best_rf = rf_grid.best_estimator_

feature_names = (best_rf.named_steps["prep"].get_feature_names_out())
importances = (best_rf.named_steps["model"].feature_importances_)
importance_df = pd.DataFrame({"feature": feature_names, "importance": importances})
importance_df = (importance_df.sort_values("importance", ascending=False))

print(importance_df.head(5))

best_lr = lr_grid.best_estimator_

feature_names = (best_lr.named_steps["prep"].get_feature_names_out())
coefficients = (best_lr.named_steps["model"].coef_[0])
coef_df = pd.DataFrame({"feature": feature_names, "coefficient": coefficients})
coef_df = coef_df.sort_values("coefficient", ascending=False)

print(coef_df)

for feature in ["num__support_calls_90d", "num__tenure_months", "num__n_failed_6m"]:

    coef = coef_df.loc[coef_df["feature"] == feature, "coefficient"].values[0]
    print(feature, round(coef,3))

os.makedirs("outputs", exist_ok=True)
joblib.dump(best_rf, "outputs//churn_model.joblib")
loaded_model = joblib.load("outputs//churn_model.joblib")

original_pred = best_rf.predict(X_test)
loaded_pred = loaded_model.predict(X_test)

print("Predictions identical:", np.array_equal(original_pred, loaded_pred))

test_probabilities = (best_rf.predict_proba(X_test)[:,1])
test_scores = pd.DataFrame({
    "subscriber_id":
        model_df.loc[X_test.index,"subscriber_id"],
    "churn_probability":
        test_probabilities,
    "churned":
        y_test.values
})

print(test_scores.shape)

test_scores.to_csv("outputs//test_scores.csv", index=False)
churn_test_subscribers = model_df.loc[X_test.index]