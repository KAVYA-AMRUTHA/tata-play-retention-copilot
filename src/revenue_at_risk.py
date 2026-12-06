
import numpy as np
import pandas as pd

from sklearn.linear_model import Ridge
from sklearn.model_selection import GridSearchCV

from src.config import CLEAN_DIR, OUTPUT_DIR

from src.spend_model import (
    SPEND_FEATURES,
    ALPHA_GRID,
    prepare_spend_data,
    build_spend_pipeline
)


TOP_N = 15

MIN_ACTUAL_CHURNERS = 9

OUTPUT_COLUMNS = [
    "subscriber_id",
    "churn_probability",
    "predicted_next_recharge_inr",
    "revenue_at_risk_inr",
    "segment_name",
    "churned"
]


def train_best_ridge():

    X_train, X_test, y_train, y_test = (
        prepare_spend_data()
    )

    ridge_pipeline = build_spend_pipeline(
        Ridge()
    )

    ridge_search = GridSearchCV(
        estimator=ridge_pipeline,
        param_grid={
            "regressor__alpha": ALPHA_GRID
        },
        cv=5,
        scoring="r2",
        n_jobs=-1,
        refit=True,
        error_score="raise"
    )

    ridge_search.fit(
        X_train,
        y_train
    )

    print("\nBEST RIDGE SPEND MODEL")
    print("-----------------------")

    print("Training rows:", len(X_train))

    print(
        "Best alpha:",
        ridge_search.best_params_[
            "regressor__alpha"
        ]
    )

    print(
        "Best CV R2:",
        round(ridge_search.best_score_, 6)
    )

    return ridge_search.best_estimator_


def main():

    print("=" * 70)
    print("PART C - REVENUE AT RISK")
    print("=" * 70)

    # Load required input files

    subscribers = pd.read_csv(
        CLEAN_DIR / "subscribers.csv"
    )

    test_scores = pd.read_csv(
        OUTPUT_DIR / "test_scores.csv"
    )

    segments = pd.read_csv(
        OUTPUT_DIR / "segments.csv"
    )

    print("\nINPUT FILE VERIFICATION")
    print("------------------------")

    print(
        "Clean subscribers:",
        subscribers.shape
    )

    print(
        "Churn test scores:",
        test_scores.shape
    )

    print(
        "Customer segments:",
        segments.shape
    )

    assert len(subscribers) == 2400

    assert len(test_scores) == 480

    assert len(segments) == 2400

    assert subscribers[
        "subscriber_id"
    ].is_unique

    assert test_scores[
        "subscriber_id"
    ].is_unique

    assert segments[
        "subscriber_id"
    ].is_unique

    assert test_scores[
        "churn_probability"
    ].between(0, 1).all()

    assert test_scores[
        "churned"
    ].sum() == 103

    # Train tuned Ridge model

    print("\nTraining best Ridge spend model...")

    ridge_model = train_best_ridge()

    # Join churn scores with subscriber features

    scored_subscribers = test_scores.merge(
        subscribers[
            ["subscriber_id"] + SPEND_FEATURES
        ],
        on="subscriber_id",
        how="left",
        validate="one_to_one"
    )

    # Join customer segment names

    scored_subscribers = (
        scored_subscribers.merge(
            segments[
                ["subscriber_id", "segment_name"]
            ],
            on="subscriber_id",
            how="left",
            validate="one_to_one"
        )
    )

    print("\nMERGED DATASET")
    print("---------------")

    print(
        "Merged rows:",
        len(scored_subscribers)
    )

    print(
        "Missing values:",
        scored_subscribers.isna().sum().sum()
    )

    assert len(scored_subscribers) == 480

    assert (
        scored_subscribers.isna().sum().sum()
        == 0
    )

    # Predict next-cycle recharge

    X_spend = scored_subscribers[
        SPEND_FEATURES
    ]

    predicted_recharge = ridge_model.predict(
        X_spend
    )

    scored_subscribers[
        "predicted_next_recharge_inr"
    ] = predicted_recharge

    assert np.isfinite(
        predicted_recharge
    ).all()

    assert (
        predicted_recharge >= 0
    ).all()

    # Calculate revenue at risk

    scored_subscribers[
        "revenue_at_risk_inr"
    ] = (
        scored_subscribers["churn_probability"]
        *
        scored_subscribers[
            "predicted_next_recharge_inr"
        ]
    )

    print("\nPREDICTED RECHARGE SUMMARY")
    print("---------------------------")

    print(
        scored_subscribers[
            "predicted_next_recharge_inr"
        ].describe().round(4)
    )

    print("\nREVENUE AT RISK SUMMARY")
    print("------------------------")

    print(
        scored_subscribers[
            "revenue_at_risk_inr"
        ].describe().round(4)
    )

    # Rank all 480 subscribers

    ranked_subscribers = (
        scored_subscribers.sort_values(
            by=[
                "revenue_at_risk_inr",
                "subscriber_id"
            ],
            ascending=[False, True]
        )
        .reset_index(drop=True)
    )

    # Select top 15 subscribers

    priority = ranked_subscribers.head(
        TOP_N
    )[OUTPUT_COLUMNS].copy()

    print("\nTOP 15 RETENTION PRIORITY SUBSCRIBERS")
    print("--------------------------------------")

    display_priority = priority.copy()

    display_priority.insert(
        0,
        "rank",
        range(1, TOP_N + 1)
    )

    print(
        display_priority.round({
            "churn_probability": 6,
            "predicted_next_recharge_inr": 2,
            "revenue_at_risk_inr": 2
        }).to_string(index=False)
    )

    # Business metrics

    actual_churners = int(
        priority["churned"].sum()
    )

    actual_stayed = (
        TOP_N - actual_churners
    )

    precision_at_15 = (
        actual_churners / TOP_N
    )

    total_top15_risk = priority[
        "revenue_at_risk_inr"
    ].sum()

    total_all_risk = scored_subscribers[
        "revenue_at_risk_inr"
    ].sum()

    print("\nRETENTION PRIORITY SUMMARY")
    print("---------------------------")

    print("Subscribers scored:", 480)

    print("Priority subscribers:", TOP_N)

    print(
        "Actual churners in top 15:",
        actual_churners
    )

    print(
        "Actual stayed in top 15:",
        actual_stayed
    )

    print(
        "Precision at 15:",
        f"{precision_at_15:.4f}"
    )

    print(
        "Actual churn percentage:",
        f"{precision_at_15 * 100:.2f}%"
    )

    print(
        "Total top 15 revenue at risk: INR",
        f"{total_top15_risk:,.2f}"
    )

    print(
        "Total revenue at risk for all 480: INR",
        f"{total_all_risk:,.2f}"
    )

    print("\nTOP 15 SEGMENT DISTRIBUTION")
    print("----------------------------")

    print(
        priority["segment_name"].value_counts()
    )

    print("\nTOP 15 CHURN COUNTS BY SEGMENT")
    print("-------------------------------")

    print(
        priority.groupby("segment_name")
        ["churned"]
        .agg(["count", "sum"])
        .rename(columns={
            "count": "subscribers",
            "sum": "actual_churners"
        })
        .to_string()
    )

    # Save required output

    OUTPUT_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    output_path = (
        OUTPUT_DIR / "retention_priority.csv"
    )

    priority.to_csv(
        output_path,
        index=False
    )

    print("\nOUTPUT FILE GENERATED")
    print("----------------------")

    print("Path:", output_path)

    print("Shape:", priority.shape)

    print("Columns:", priority.columns.tolist())

    # Reload and validate saved CSV

    saved_priority = pd.read_csv(
        output_path
    )

    assert saved_priority.shape == (15, 6)

    assert (
        saved_priority.columns.tolist()
        == OUTPUT_COLUMNS
    )

    assert saved_priority[
        "subscriber_id"
    ].is_unique

    assert (
        saved_priority.isna().sum().sum()
        == 0
    )

    assert saved_priority[
        "revenue_at_risk_inr"
    ].is_monotonic_decreasing

    assert np.allclose(
        saved_priority["revenue_at_risk_inr"],
        saved_priority["churn_probability"]
        *
        saved_priority[
            "predicted_next_recharge_inr"
        ]
    )

    assert set(
        saved_priority["subscriber_id"]
    ).issubset(
        set(test_scores["subscriber_id"])
    )

    print("\nACCEPTANCE CRITERION")
    print("---------------------")

    print(
        "Minimum actual churners required:",
        MIN_ACTUAL_CHURNERS
    )

    print(
        "Actual churners identified:",
        actual_churners
    )

    acceptance_passed = (
        actual_churners >= MIN_ACTUAL_CHURNERS
    )

    print(
        "Acceptance criterion:",
        "PASS" if acceptance_passed
        else "FAIL"
    )

    print("\nIMPORTANT LIMITATION")
    print("---------------------")

    print(
        "This is a retrospective priority list "
        "using test subscribers with known outcomes."
    )

    print(
        "It demonstrates the prioritisation method "
        "and is not a forward-looking evaluation."
    )

    print(
        "The churn labels are not used to rank "
        "the subscribers."
    )

    print(
        "The spend model's training split is "
        "separate from the churn model's split."
    )

    print("\nFINAL VALIDATION")
    print("----------------")

    print("480 test subscribers scored: PASS")
    print("Tuned Ridge spend model: PASS")
    print("Customer segments joined: PASS")
    print("Revenue at risk calculated: PASS")
    print("Top 15 sorted correctly: PASS")
    print("Required output columns: PASS")
    print("Unique subscriber IDs: PASS")
    print("Missing values: 0")

    print(
        "Minimum actual churners:",
        "PASS" if acceptance_passed
        else "FAIL"
    )

    if acceptance_passed:

        print(
            "\nALL REVENUE AT RISK CHECKS PASSED"
        )

    else:

        print(
            "\nREVENUE AT RISK REQUIRES REVIEW"
        )


if __name__ == "__main__":
    main()
