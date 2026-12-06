
import pandas as pd

from src.config import (
    CLEAN_DIR,
    AS_OF_DATE,
    WINDOW_START,
    FEATURE_COLUMNS,
    NUMERIC_FEATURES,
    CATEGORICAL_FEATURES,
    LEAKAGE_COLUMNS,
    TARGET
)


def build_features(subscribers=None, recharges=None):

    # Load cleaned datasets
    if subscribers is None:
        subscribers = pd.read_csv(
            CLEAN_DIR / "subscribers.csv"
        )

    if recharges is None:
        recharges = pd.read_csv(
            CLEAN_DIR / "recharges.csv"
        )

    subscribers = subscribers.copy()
    recharges = recharges.copy()

    # Convert recharge dates
    recharges["recharge_date"] = pd.to_datetime(
        recharges["recharge_date"]
    )

    as_of_date = pd.Timestamp(AS_OF_DATE)
    window_start = pd.Timestamp(WINDOW_START)

    # Keep recharges within the observation window
    recharges = recharges[
        (recharges["recharge_date"] >= window_start)
        & (recharges["recharge_date"] <= as_of_date)
    ]

    # Successful recharges
    successful = recharges[
        recharges["status"] == "success"
    ]

    # Failed recharges
    failed = recharges[
        recharges["status"] == "failed"
    ]

    # Feature 1: Successful recharge count
    success_counts = successful.groupby(
        "subscriber_id"
    ).size()

    subscribers["n_success_6m"] = (
        subscribers["subscriber_id"]
        .map(success_counts)
        .fillna(0)
        .astype(int)
    )

    # Feature 2: Failed recharge count
    failed_counts = failed.groupby(
        "subscriber_id"
    ).size()

    subscribers["n_failed_6m"] = (
        subscribers["subscriber_id"]
        .map(failed_counts)
        .fillna(0)
        .astype(int)
    )

    # Feature 3: Days since last successful recharge
    # Feature 3: Days since last successful recharge
    last_success = successful.groupby(
        "subscriber_id"
    )["recharge_date"].max()

# Handle subscribers without successful recharge history.
    if last_success.empty:

        last_success_dates = pd.Series(
            pd.NaT,
            index=subscribers.index,
            dtype="datetime64[ns]",
        )

    else:

        last_success_dates = pd.to_datetime(
            subscribers["subscriber_id"].map(last_success)
        )

    subscribers["recency_days"] = (
        as_of_date - last_success_dates
    ).dt.days

    return subscribers


def main():

    df = build_features()

    print("=" * 65)
    print("PART B - FEATURE ENGINEERING")
    print("=" * 65)

    print("\nModelling table shape:", df.shape)

    print("\nTotal subscribers:", len(df))

    print("\nTARGET CLASS BALANCE")
    print("--------------------")

    print("Churned:", (df[TARGET] == 1).sum())
    print("Stayed:", (df[TARGET] == 0).sum())

    print(
        "Churn rate:",
        round(df[TARGET].mean() * 100, 2),
        "%"
    )

    print("\nFEATURE COUNTS")
    print("--------------")

    print("Numerical features:", len(NUMERIC_FEATURES))
    print("Categorical features:", len(CATEGORICAL_FEATURES))
    print("Total predictive features:", len(FEATURE_COLUMNS))

    print("\nNEW FEATURE SUMMARY")
    print("-------------------")

    new_features = [
        "n_success_6m",
        "n_failed_6m",
        "recency_days"
    ]

    print(df[new_features].describe().round(2))

    print("\nMISSING VALUES")
    print("--------------")

    print(df[new_features].isna().sum())

    print("\nTotal successful recharge count:",
          df["n_success_6m"].sum())

    print("Total failed recharge count:",
          df["n_failed_6m"].sum())

    print("\nFIRST 10 SUBSCRIBERS")
    print("--------------------")

    print(
        df[
            ["subscriber_id"] + new_features
        ].head(10).to_string(index=False)
    )

    print("\nLEAKAGE COLUMNS")
    print("---------------")

    for column in LEAKAGE_COLUMNS:
        print(column)

    # Validate required results
    assert len(df) == 2400
    assert df["subscriber_id"].is_unique
    assert (df[TARGET] == 1).sum() == 514
    assert df["recency_days"].isna().sum() == 76
    assert len(NUMERIC_FEATURES) == 12
    assert len(CATEGORICAL_FEATURES) == 4
    assert len(FEATURE_COLUMNS) == 16

    assert not set(LEAKAGE_COLUMNS).intersection(
        FEATURE_COLUMNS
    )

    print("\nALL FEATURE VALIDATION CHECKS PASSED")


if __name__ == "__main__":
    main()
