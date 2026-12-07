import pandas as pd
import numpy as np
import os
import sqlite3

def profile_dataframe(df, df_name):
    print(f"\n{df_name.upper()} DATASET PROFILE")

    # Shape
    print(f"\nShape: {df.shape}")     #Shows rows and columns

    # Data Types
    print("\nData Types:")
    print(df.dtypes)

    # Missing Values
    missing = pd.DataFrame({
        "Missing_Count": df.isnull().sum(),
        "Missing_Percentage": round((df.isnull().sum() / len(df)) * 100, 2)
    })
    #print(type(missing))
    print("\nMissing Values:")
    print(missing)

    # Duplicate Rows
    duplicate = df.duplicated().sum()
    print(f"\n{df_name} duplicate rows : {duplicate}")

subscribers = pd.read_csv("data//raw//subscribers.csv")
recharges = pd.read_csv("data//raw//recharges.csv")
profile_dataframe(subscribers,"Subscribers")
profile_dataframe(recharges, "Recharges")

#DISTINCT IDs
print(f"Distinct subscriber_id: " f"{subscribers['subscriber_id'].nunique()}")
print(f"Distinct recharge_id: " f"{recharges['recharge_id'].nunique()}")

#AGE CHECK
age_numeric = pd.to_numeric(subscribers['age'],errors='coerce')
blank_age = subscribers['age'].isnull().sum()
invalid_age = age_numeric[(age_numeric < 10) | (age_numeric > 100)].count()

print(f"Blank Age Values: {blank_age}")
print(f"Age Outside 10-100: {invalid_age}")

#PAYMENT MODE
blank_payment = (subscribers['payment_mode'].replace('', np.nan).isna().sum())
print(f"Blank Payment Mode: {blank_payment}")

#CITY
print("Distinct Raw City Spellings:",subscribers['city'].nunique(dropna=True))

#AUTO RENEW"
print("Distinct Raw Auto Renew Spellings:",subscribers['auto_renew'].nunique(dropna=True))

#NEXT CYCLE RECHARGE
blank_next_cycle = (subscribers['next_cycle_recharge_inr'].isna().sum())
print(f"Blank next_cycle_recharge_inr: " f"{blank_next_cycle}")

#AMOUNT INR
amount_numeric = pd.to_numeric(recharges['amount_inr'],errors='coerce')
invalid_amount = (amount_numeric.isna() & recharges['amount_inr'].notna()).sum()
print(f"Non-Numeric amount_inr Values: " f"{invalid_amount}")

#STATUS
print("Distinct Raw Status Spellings:", recharges['status'].nunique(dropna=True))

#FOREIGN KEY CHECK
missing_subscribers = recharges[
    ~recharges['subscriber_id'].isin(
        subscribers['subscriber_id']
    )
]

print("Recharge records with invalid subscriber_id:", len(missing_subscribers))

#SUMMARY
subscriber_summary = pd.DataFrame({
    'Metric': [
        'Rows',
        'Duplicate Rows',
        'Distinct subscriber_id'
    ],
    'Value': [
        len(subscribers),
        subscribers.duplicated().sum(),
        subscribers['subscriber_id'].nunique()
    ]
})

recharge_summary = pd.DataFrame({
    'Metric': [
        'Rows',
        'Duplicate Rows',
        'Distinct recharge_id'
    ],
    'Value': [
        len(recharges),
        recharges.duplicated().sum(),
        recharges['recharge_id'].nunique()
    ]
})

print("\nSubscribers Summary")
print(subscriber_summary)

print("\nRecharges Summary")
print(recharge_summary)

#Remove Duplicates
subscribers_new = subscribers.copy()
subscribers_new = subscribers_new.drop_duplicates()
print("\nRows after removing duplicates:", len(subscribers_new))

#Standardise city names
subscribers_new["city"] = subscribers_new["city"].astype(str).str.strip().str.lower()
city_map = {
    "chennai": "Chennai",
    "bengaluru": "Bengaluru",
    "pune": "Pune",
    "mumbai": "Mumbai",
    "bombay": "Mumbai",
    "madras": "Chennai",
    "hyderabad": "Hyderabad",
    "bangalore": "Bengaluru",
    "kolkata": "Kolkata",
    "new delhi": "Delhi",
    "hyd": "Hyderabad",
    "delhi": "Delhi",
    "calcutta": "Kolkata"
}

subscribers_new["city"] = subscribers_new["city"].replace(city_map)
print("\n", subscribers_new["city"].value_counts().sort_index())
#print(subscribers_new['city'].unique())

#standardise Auto Renew values
subscribers_new["auto_renew"] = (subscribers_new["auto_renew"].astype(str).str.strip().str.lower())
auto_renew_map = {
    "yes": "Yes",
    "y": "Yes",
    "no": "No",
    "n": "No"
}
subscribers_new["auto_renew"] = (subscribers_new["auto_renew"].replace(auto_renew_map))
print("\n", subscribers_new["auto_renew"].value_counts())
#print(subscribers_new['auto_renew'].unique())

#standardise age
subscribers_new["age"] = pd.to_numeric(subscribers_new["age"], errors="coerce")
subscribers_new.loc[(subscribers_new["age"] < 10) | (subscribers_new["age"] > 100), "age"] = np.nan
print("\n", "Missing age:", subscribers_new["age"].isna().sum())

#standardise payment mode
subscribers_new["payment_mode"] = (subscribers_new["payment_mode"].replace("", np.nan))
print("\n", "Missing payment_mode:", subscribers_new["payment_mode"].isna().sum())

if "churned" in subscribers_new.columns:
    churn_count = (subscribers_new["churned"] == 1).sum()

    churn_pct = round((churn_count / len(subscribers_new)) * 100, 2)
    print(f"\nChurned Subscribers: {churn_count} ({churn_pct}%)")

recharges_new = recharges.copy()

recharges_new = recharges_new.drop_duplicates()
recharges_new = recharges_new[recharges_new["subscriber_id"].isin(subscribers_new["subscriber_id"])]
print("\nRows after removing duplicates and remove orphan Id's:", len(recharges_new))

recharges_new["status"] = (recharges_new["status"].str.strip().str.lower())

recharges_new["recharge_date"] = pd.to_datetime(recharges_new["recharge_date"],errors="coerce")

recharges_new["amount_inr"] = pd.to_numeric(recharges_new["amount_inr"],errors="coerce")

recharges_new = recharges_new.merge(
    subscribers_new[["subscriber_id", "monthly_recharge_inr"]],on="subscriber_id",how="left")
rebuilt_count = recharges_new["amount_inr"].isna().sum()
recharges_new["amount_inr"] = (recharges_new["amount_inr"].fillna(recharges_new["monthly_recharge_inr"]))
success_total = (recharges_new.loc[recharges_new["status"] == "success","amount_inr"].sum())

print(f"Amounts rebuilt: {rebuilt_count}")
print(recharges_new["status"].value_counts())
print(f"\nTotal Successful Recharge Amount: " f"INR {success_total:,.0f}")

#saving new csv files
os.makedirs("data//clean", exist_ok=True)
subscribers_new.to_csv("data//clean//subscribers.csv",index=False)
recharges_new.to_csv("data//clean//recharges.csv",index=False)
plans = pd.read_csv("data//raw//plans.csv")
plans.to_csv("data//clean//plans.csv", index=False)

import os

os.makedirs("sql", exist_ok=True)
conn = sqlite3.connect("data//tataplay.db")

subscribers_new.to_sql("subscribers", conn, if_exists="replace", index=False)
recharges_new.to_sql("recharges", conn, if_exists="replace", index=False)
plans.to_sql("plans", conn, if_exists="replace", index=False)

queries = """
-- Q1 Revenue by Plan

SELECT
    p.plan_name,
    SUM(r.amount_inr) AS total_revenue,
    AVG(r.amount_inr) AS avg_revenue,
    COUNT(DISTINCT r.subscriber_id) AS subscribers
FROM recharges r
INNER JOIN subscribers s
    ON r.subscriber_id = s.subscriber_id
INNER JOIN plans p
    ON s.plan_id = p.plan_id
WHERE r.status = 'success'
GROUP BY p.plan_name
ORDER BY total_revenue DESC;

-- Q2 Subscribers Never Successfully Recharged

SELECT s.*
FROM subscribers s
LEFT JOIN recharges r
     ON s.subscriber_id = r.subscriber_id
    AND r.status = 'success'
WHERE r.recharge_id IS NULL;

-- Q3 Ranking Within City

WITH city_spend AS
(
    SELECT
        s.city,
        s.subscriber_id,
        SUM(r.amount_inr) AS total_amount
    FROM subscribers s
    JOIN recharges r
      ON s.subscriber_id = r.subscriber_id
    WHERE r.status = 'success'
    GROUP BY s.city,s.subscriber_id
)

SELECT
    city,
    subscriber_id,
    total_amount,

    RANK() OVER
    (
        PARTITION BY city
        ORDER BY total_amount DESC
    ) AS rank_num,

    DENSE_RANK() OVER
    (
        PARTITION BY city
        ORDER BY total_amount DESC
    ) AS dense_rank_num,

    ROW_NUMBER() OVER
    (
        PARTITION BY city
        ORDER BY total_amount DESC,
                 subscriber_id
    ) AS row_num
FROM city_spend;

-- Q4 Running Total

SELECT
    recharge_id,
    recharge_date,
    amount_inr,

    SUM(amount_inr) OVER
    (
        ORDER BY recharge_date,
                 recharge_id
    ) AS running_total

FROM recharges
WHERE subscriber_id='TP00010'
AND status='success'
ORDER BY recharge_date,recharge_id;
"""

with open("sql//queries.sql", "w") as f:
    f.write(queries)

q1 = """
SELECT
    p.plan_name,
    SUM(r.amount_inr) AS total_revenue,
    AVG(r.amount_inr) AS avg_revenue,
    COUNT(DISTINCT r.subscriber_id) AS subscribers
FROM recharges r
INNER JOIN subscribers s
    ON r.subscriber_id = s.subscriber_id
INNER JOIN plans p
    ON s.plan_id = p.plan_id
WHERE r.status='success'
GROUP BY p.plan_name
ORDER BY total_revenue DESC
"""

q1_result = pd.read_sql(q1, conn)
print(q1_result)

merged = (recharges_new.merge(subscribers_new[["subscriber_id","plan_id"]],on="subscriber_id")
    .merge(plans[["plan_id","plan_name"]], on="plan_id"))

pandas_q1 = (merged[merged["status"] == "success"].groupby("plan_name")
    .agg(
        total_revenue=("amount_inr","sum"),
        avg_revenue=("amount_inr","mean"),
        subscribers=("subscriber_id","nunique")
    )
    .reset_index())

print("\n\n", pandas_q1)

q2 ='''
SELECT s.*
FROM subscribers s
LEFT JOIN recharges r
     ON s.subscriber_id = r.subscriber_id
    AND r.status = 'success'
WHERE r.recharge_id IS NULL'''
q2_result = pd.read_sql(q2, conn)
print("\n", q2_result)

q3 = '''
WITH city_spend AS
(
    SELECT
        s.city,
        s.subscriber_id,
        SUM(r.amount_inr) AS total_amount
    FROM subscribers s
    JOIN recharges r
      ON s.subscriber_id = r.subscriber_id
    WHERE r.status = 'success'
    GROUP BY s.city,s.subscriber_id
)

SELECT
    city,
    subscriber_id,
    total_amount,

    RANK() OVER
    (
        PARTITION BY city
        ORDER BY total_amount DESC
    ) AS rank_num,

    DENSE_RANK() OVER
    (
        PARTITION BY city
        ORDER BY total_amount DESC
    ) AS dense_rank_num,

    ROW_NUMBER() OVER
    (
        PARTITION BY city
        ORDER BY total_amount DESC,
                 subscriber_id
    ) AS row_num
FROM city_spend
    '''
q3_result = pd.read_sql(q3, conn)
print(q3_result)

q4 = '''
SELECT
    recharge_id,
    recharge_date,
    amount_inr,

    SUM(amount_inr) OVER
    (
        ORDER BY recharge_date,
                 recharge_id
    ) AS running_total

FROM recharges
WHERE subscriber_id='TP00010'
AND status='success'
ORDER BY recharge_date,recharge_id
'''
q4_result = pd.read_sql(q4, conn)
print(q4_result)