from features import build_recharge_features
import json
import sqlite3
import numpy as np
import pandas as pd
import joblib

from pydantic import BaseModel
from typing import Literal

from rag import retrieve
from llm_client import call_llm


class RetentionBrief(BaseModel):

    subscriber_id: str

    risk_band: Literal[
        "High",
        "Medium",
        "Low"
    ]

    recommended_action: str

    policy_source: str

priority_df = pd.read_csv("outputs//retention_priority.csv")

segment_df = pd.read_csv("outputs//segments.csv")

model = joblib.load("outputs//churn_model.joblib")

conn = sqlite3.connect("data//tataplay.db")

results = []

for _, row in priority_df.iterrows():

    subscriber_id = row["subscriber_id"]

    churn_probability = float(
        row["churn_probability"]
    )

    if churn_probability >= 0.40:

        risk_band = "High"

    elif churn_probability >= 0.20:

        risk_band = "Medium"

    else:

        risk_band = "Low"

    # ------------------------------
    # SQL read
    # ------------------------------

    sql = f"""
    SELECT
        subscriber_id,
        tenure_months
    FROM subscribers
    WHERE subscriber_id =
        '{subscriber_id}'
    """

    subscriber = pd.read_sql(sql, conn)

    failed_sql = f"""
    SELECT
        COUNT(*) AS n_failed
    FROM recharges
    WHERE subscriber_id =
        '{subscriber_id}'
    AND status = 'failed'
    """

    failed_df = pd.read_sql(failed_sql, conn)

    tenure_months = int(
        subscriber.iloc[0][
            "tenure_months"
        ]
    )

    failed_recharges = int(
        failed_df.iloc[0][
            "n_failed"
        ]
    )


    seg = segment_df[
        segment_df["subscriber_id"]
        == subscriber_id
    ]

    segment_name = (
        seg.iloc[0]["segment_name"]
    )

    query = (
        f"retention offer for a "
        f"{risk_band} risk subscriber "
        f"with {tenure_months} "
        f"months tenure and "
        f"{failed_recharges} "
        f"failed recharges"
    )

    retrieved = retrieve(
        query,
        k=3
    )

    context_parts = []

    for item in retrieved:

        context_parts.append(
            f"[{item['source']}]\n"
            f"{item['text']}"
        )

    context = "\n\n".join(
        context_parts
    )

    messages = [

        {
            "role": "system",

            "content":
"""
RETENTION BRIEF

Reply with one JSON object only.

Use only the policy context.
"""
        },

        {
            "role": "user",

            "content":
f"""FACTS:
subscriber_id: {subscriber_id}
risk_band: {risk_band}
tenure_months: {tenure_months}
failed_recharges_6m: {failed_recharges}
segment: {segment_name}

POLICY CONTEXT:
{context}
"""
        }
    ]

    response = call_llm(
        messages
    )

    try:

        data = json.loads(
            response
        )

        brief = RetentionBrief(
            **data
        )

        # consistency checks

        assert (
            brief.subscriber_id
            == subscriber_id
        )

        assert (
            brief.risk_band
            == risk_band
        )

        assert (
            brief.policy_source
            ==
            "retention_offers_policy.txt"
        )

        results.append(
            {
                "subscriber_id":
                    subscriber_id,

                "risk_band":
                    risk_band,

                "segment_name":
                    segment_name,

                "brief":
                    brief.model_dump()
            }
        )

    except Exception as e:

        print(
            f"Validation failed "
            f"for {subscriber_id}"
        )

        print(e)


with open(
    "outputs//retention_briefs.jsonl",
    "w",
    encoding="utf-8"
) as f:

    for row in results:

        f.write(
            json.dumps(row)
            + "\n"
        )

print(
    "Saved outputs//" "retention_briefs.jsonl"
)


briefs = pd.DataFrame(results)

print("\nValid Briefs")
print(len(briefs))

print("\nRisk Bands")

if len(briefs):

    print(
        briefs["risk_band"]
        .value_counts()
    )