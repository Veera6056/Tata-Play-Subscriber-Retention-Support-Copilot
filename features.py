import pandas as pd

SNAPSHOT_DATE = pd.Timestamp("2026-03-31")
def build_recharge_features(subscribers, recharges, snapshot_date = SNAPSHOT_DATE):

    success = recharges[recharges["status"] == "success"]

    failed = recharges[recharges["status"] == "failed"]
    success_count = (success.groupby("subscriber_id").size().reset_index(name="n_success_6m"))
    failed_count = (failed.groupby("subscriber_id").size().reset_index(name="n_failed_6m"))
    last_success = (success.groupby("subscriber_id")["recharge_date"].max()
        .reset_index(name="last_success_date"))
    last_success["recency_days"] = (snapshot_date - last_success["last_success_date"]).dt.days
    model_df = subscribers.copy()
    model_df = model_df.merge(success_count, on="subscriber_id", how="left")
    model_df = model_df.merge(failed_count, on="subscriber_id", how="left")
    model_df = model_df.merge(last_success[["subscriber_id", "recency_days"]],
        on="subscriber_id", how="left")
    model_df["n_success_6m"] = (model_df["n_success_6m"].fillna(0).astype(int))
    model_df["n_failed_6m"] = (model_df["n_failed_6m"].fillna(0).astype(int))

    return model_df

def build_single_subscriber_features(
        subscriber_df,
        recharges_df,
        snapshot_date = SNAPSHOT_DATE):
    """
    Build recharge features for a single subscriber.
    """

    return build_recharge_features(
        subscriber_df,
        recharges_df,
        snapshot_date
    )