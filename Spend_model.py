import pandas as pd
from sklearn.preprocessing import StandardScaler
from sklearn.cluster import KMeans
import matplotlib.pyplot as plt
from scipy.spatial.distance import euclidean
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.linear_model import LinearRegression
from sklearn.linear_model import Ridge
from sklearn.model_selection import GridSearchCV
from sklearn.linear_model import Lasso
from sklearn.metrics import (r2_score, mean_absolute_error, mean_squared_error, silhouette_score)
import numpy as np
from Churn_prediction import (best_rf, X_test as churn_X_test, y_test as churn_y_test, model_df, churn_test_subscribers)

def evaluate(model, X_test, y_test):

    pred = model.predict(X_test)
    r2 = r2_score(y_test, pred)
    mae = mean_absolute_error(y_test, pred)
    rmse = np.sqrt(mean_squared_error(y_test, pred))

    return r2, mae, rmse


subscribers = pd.read_csv("data//clean//subscribers.csv")

cluster_features = ["tenure_months", "hours_watched_per_week", "monthly_recharge_inr"]

X = subscribers[cluster_features]
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)
results = []

for k in range(2, 9):

    kmeans = KMeans(n_clusters=k, n_init=10, random_state=42)
    labels = kmeans.fit_predict(X_scaled)
    inertia = kmeans.inertia_
    silhouette = silhouette_score(X_scaled, labels)

    results.append([k, round(inertia, 2), round(silhouette, 3)])

results_df = pd.DataFrame(results, columns=["K", "Inertia", "Silhouette" ])
print(results_df)

plt.figure(figsize=(8,5))
plt.plot(results_df["K"], results_df["Inertia"], marker="o")

plt.xlabel("Number of Clusters (K)")
plt.ylabel("Inertia")
plt.title("Elbow Method")

plt.grid(True)
plt.show()

final_k = 3

kmeans_final = KMeans(n_clusters=final_k, n_init=10, random_state=42)

subscribers["cluster"] = (kmeans_final.fit_predict(X_scaled))
print(subscribers["cluster"].value_counts().sort_index())

subscribers["segment_id"] = (kmeans_final.labels_)
segment_profile = (subscribers.groupby("segment_id").agg(
        size=("subscriber_id","count"),
        avg_tenure=("tenure_months","mean"),
        avg_hours=("hours_watched_per_week","mean"),
        avg_recharge=("monthly_recharge_inr","mean"),
        churn_rate=("churned","mean")
    ).reset_index())

segment_profile["churn_rate"] = (segment_profile["churn_rate"] * 100)

print(segment_profile.round(2))

premium_segment = (segment_profile.loc[segment_profile["avg_recharge"].idxmax(), "segment_id"])

print("Premium Segment:", premium_segment)

at_risk_segment = (segment_profile.loc[segment_profile["churn_rate"].idxmax(), "segment_id"])

print("At-Risk Segment:", at_risk_segment)

segment_names = {premium_segment: "Premium Subscribers", at_risk_segment: "At-Risk Subscribers"}

for segment in segment_profile["segment_id"]:

    if segment in segment_names:
        continue

    segment_names[segment] = (f"Core Segment {segment}")

subscribers["segment_name"] = (subscribers["segment_id"].map(segment_names))

new_subscriber = pd.DataFrame({"tenure_months":[4], "hours_watched_per_week":[15], "monthly_recharge_inr":[520]})
new_scaled = scaler.transform(new_subscriber)

distances = []

for i, centroid in enumerate(kmeans_final.cluster_centers_):

    dist = euclidean(new_scaled[0], centroid)
    distances.append([i, dist])

distance_df = pd.DataFrame(distances, columns=["segment_id", "distance"])

print(distance_df.sort_values("distance"))

nearest_cluster = (distance_df.sort_values("distance").iloc[0]["segment_id"])

print("Nearest Cluster:", nearest_cluster)

predicted_cluster = (kmeans_final.predict(new_scaled)[0])

print("Predict Cluster:", predicted_cluster)
print("Match:", nearest_cluster == predicted_cluster)

segments_file = subscribers[["subscriber_id", "segment_id", "segment_name"]]
segments_file.to_csv("outputs//segments.csv", index=False)

print("Saved outputs/segments.csv")

corr_cols = ["hours_watched_per_week", "hd_hours_per_week", "sports_hours_per_week", "channels_watched"]
corr_matrix = subscribers[corr_cols].corr()

print(corr_matrix.round(3))

for i in range(len(corr_cols)):
    for j in range(i + 1, len(corr_cols)):

        corr = corr_matrix.iloc[i, j]

        if abs(corr) > 0.9:
            print(f"{corr_cols[i]} - " f"{corr_cols[j]} : " f"{corr:.3f}")

reg_df = subscribers[subscribers["churned"] == 0].copy()

X = reg_df[[
        "monthly_recharge_inr",
        "tenure_months",
        "hours_watched_per_week",
        "hd_hours_per_week",
        "sports_hours_per_week",
        "channels_watched",
        "support_calls_90d"
    ]]

y = reg_df["next_cycle_recharge_inr"]

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.20, random_state=42)

print(len(X_train))
print(len(X_test))

lr_pipe = Pipeline([("scaler", StandardScaler()), ("model", LinearRegression())])

lr_pipe.fit(X_train, y_train)
alphas = [0.001,0.01,0.1,0.5,1,2,3,10,30,100]

ridge_pipe = Pipeline([("scaler", StandardScaler()), ("model", Ridge())])
ridge_grid = GridSearchCV(ridge_pipe, {"model__alpha": alphas}, cv=5, scoring="r2")

ridge_grid.fit(X_train, y_train)
lasso_pipe = Pipeline([("scaler", StandardScaler()), ("model", Lasso(max_iter=10000)) ])

lasso_grid = GridSearchCV(lasso_pipe, {"model__alpha": alphas}, cv=5, scoring="r2")

lasso_grid.fit(X_train, y_train)

models = {"Linear": lr_pipe, "Ridge": ridge_grid.best_estimator_, "Lasso": lasso_grid.best_estimator_}

for name, model in models.items():

    r2, mae, rmse = evaluate(model, X_test, y_test)
    print(f"{name} | " f"R2={r2:.3f} " f"MAE={mae:.2f} " f"RMSE={rmse:.2f}")

coef = pd.Series(lasso_grid.best_estimator_.named_steps["model"].coef_, index=X.columns)

print(coef)
print(coef[coef == 0])

linear_coefs = []
ridge_coefs = []

for k in range(5):

    X_sub = X_train.sample(frac=0.8, random_state=k)
    y_sub = y_train.loc[X_sub.index]
    linear_pipe = Pipeline([("scaler", StandardScaler()), ("model", LinearRegression())])
    ridge_pipe = Pipeline([("scaler", StandardScaler()), ("model", Ridge(alpha=30))])
    linear_pipe.fit(X_sub, y_sub)
    ridge_pipe.fit(X_sub, y_sub)

    linear_coef = (linear_pipe.named_steps["model"].coef_[X.columns.get_loc("hours_watched_per_week")])
    ridge_coef = (ridge_pipe.named_steps["model"].coef_[X.columns.get_loc("hours_watched_per_week")])

    linear_coefs.append(linear_coef)
    ridge_coefs.append(ridge_coef)

linear_std = np.std(linear_coefs, ddof=0)
ridge_std = np.std(ridge_coefs, ddof=0)

print("Linear Regression Std:", round(linear_std,3))
print("Ridge Std:", round(ridge_std,3))

#best_rf = joblib.load("outputs//churn_model.joblib")
churn_prob = best_rf.predict_proba(churn_X_test)[:, 1]
best_ridge = ridge_grid.best_estimator_

ridge_features = [
    "monthly_recharge_inr",
    "tenure_months",
    "hours_watched_per_week",
    "hd_hours_per_week",
    "sports_hours_per_week",
    "channels_watched",
    "support_calls_90d"
]

ridge_X = churn_test_subscribers[ridge_features]

predicted_recharge = best_ridge.predict(ridge_X)
revenue_at_risk = (churn_prob * predicted_recharge)
retention_df = pd.DataFrame({
    "subscriber_id":
        churn_test_subscribers["subscriber_id"].values,

    "churn_probability":
        churn_prob,

    "predicted_next_recharge_inr":
        predicted_recharge,

    "revenue_at_risk_inr":
        revenue_at_risk,

    "churned":
        churn_y_test.values
})

retention_df = retention_df.merge(subscribers[["subscriber_id", "segment_name"]],
    on="subscriber_id", how="left")
top15 = (retention_df.sort_values("revenue_at_risk_inr", ascending=False).head(15))

print(top15)

total_risk = (top15["revenue_at_risk_inr"].sum())

actual_churners = (top15["churned"].sum())

print(f"Total Revenue At Risk: " f"INR {total_risk:,.2f}")

print(f"Actual Churners in Top 15: " f"{actual_churners}")
print(f"Churners in Top 15: " f"{actual_churners}/15")
top15.to_csv("outputs//retention_priority.csv", index=False)

print("Saved outputs/retention_priority.csv")

print(len(churn_prob))
print(len(predicted_recharge))
print(len(churn_y_test))