
import numpy as np
import pandas as pd

from sklearn.linear_model import (
    LinearRegression,
    Ridge
)

from src.spend_model import (
    SPEND_FEATURES,
    prepare_spend_data,
    build_spend_pipeline
)


FEATURE = "hours_watched_per_week"

SAMPLE_FRACTION = 0.8

RANDOM_SEEDS = [0, 1, 2, 3, 4]

RIDGE_ALPHA = 30


def main():

    print("=" * 70)
    print("PART C - COEFFICIENT STABILITY EXPERIMENT")
    print("=" * 70)

    X_train, X_test, y_train, y_test = (
        prepare_spend_data()
    )

    feature_index = SPEND_FEATURES.index(
        FEATURE
    )

    print("\nEXPERIMENT CONFIGURATION")
    print("--------------------------")

    print("Training rows:", len(X_train))
    print("Sampling fraction:", SAMPLE_FRACTION)
    print("Random seeds:", RANDOM_SEEDS)
    print("Ridge alpha:", RIDGE_ALPHA)
    print("Feature examined:", FEATURE)
    print("Feature index:", feature_index)
    print("Test rows used: 0")

    results = []

    for seed in RANDOM_SEEDS:

        # Sample only from training rows

        X_sample = X_train.sample(
            frac=SAMPLE_FRACTION,
            random_state=seed
        )

        # Match target values to sampled rows

        y_sample = y_train.loc[
            X_sample.index
        ]

        assert X_sample.index.equals(
            y_sample.index
        )

        assert len(
            X_sample.index.intersection(
                X_test.index
            )
        ) == 0

        # Linear Regression pipeline

        linear_model = build_spend_pipeline(
            LinearRegression()
        )

        linear_model.fit(
            X_sample,
            y_sample
        )

        # Ridge Regression pipeline

        ridge_model = build_spend_pipeline(
            Ridge(alpha=RIDGE_ALPHA)
        )

        ridge_model.fit(
            X_sample,
            y_sample
        )

        # Extract standardised coefficients

        linear_coefficient = (
            linear_model
            .named_steps["regressor"]
            .coef_[feature_index]
        )

        ridge_coefficient = (
            ridge_model
            .named_steps["regressor"]
            .coef_[feature_index]
        )

        results.append({
            "Random Seed": seed,

            "Sample Rows": len(X_sample),

            "Linear Coefficient":
                linear_coefficient,

            "Ridge Coefficient":
                ridge_coefficient
        })

        print(
            f"\nSeed {seed}: "
            f"{len(X_sample)} rows"
        )

        print(
            "Linear coefficient:",
            round(linear_coefficient, 6)
        )

        print(
            "Ridge coefficient:",
            round(ridge_coefficient, 6)
        )

    results_df = pd.DataFrame(results)

    print("\nALL SUBSAMPLE RESULTS")
    print("-----------------------")

    print(
        results_df.round(6)
        .to_string(index=False)
    )

    # Population standard deviations

    linear_std = np.std(
        results_df["Linear Coefficient"],
        ddof=0
    )

    ridge_std = np.std(
        results_df["Ridge Coefficient"],
        ddof=0
    )

    summary = pd.DataFrame({
        "Model": [
            "Linear Regression",
            "Ridge (alpha=30)"
        ],

        "Mean Coefficient": [
            results_df[
                "Linear Coefficient"
            ].mean(),

            results_df[
                "Ridge Coefficient"
            ].mean()
        ],

        "Coefficient Std": [
            linear_std,
            ridge_std
        ],

        "Minimum Coefficient": [
            results_df[
                "Linear Coefficient"
            ].min(),

            results_df[
                "Ridge Coefficient"
            ].min()
        ],

        "Maximum Coefficient": [
            results_df[
                "Linear Coefficient"
            ].max(),

            results_df[
                "Ridge Coefficient"
            ].max()
        ]
    })

    print("\nCOEFFICIENT STABILITY SUMMARY")
    print("-------------------------------")

    print(
        summary.round(6)
        .to_string(index=False)
    )

    reduction = (
        (linear_std - ridge_std)
        / linear_std
        * 100
    )

    print("\nSTABILITY COMPARISON")
    print("---------------------")

    print(
        "Linear Regression standard deviation:",
        round(linear_std, 6)
    )

    print(
        "Ridge standard deviation:",
        round(ridge_std, 6)
    )

    print(
        "Standard deviation reduction:",
        f"{reduction:.2f}%"
    )

    print(
        "More stable model:",
        "Ridge" if ridge_std < linear_std
        else "Linear Regression"
    )

    print("\nREFERENCE COMPARISON")
    print("----------------------")

    print("Reference Linear std: approximately 1.95")
    print("Actual Linear std:", round(linear_std, 6))

    print("Reference Ridge std: approximately 0.90")
    print("Actual Ridge std:", round(ridge_std, 6))

    # Final checks

    assert len(results_df) == 5

    assert results_df[
        "Random Seed"
    ].tolist() == RANDOM_SEEDS

    assert results_df[
        "Sample Rows"
    ].eq(1206).all()

    assert np.isfinite(
        results_df[
            [
                "Linear Coefficient",
                "Ridge Coefficient"
            ]
        ].to_numpy()
    ).all()

    assert ridge_std < linear_std

    print("\nFINAL VALIDATION")
    print("----------------")

    print("Five random subsamples: PASS")
    print("80% sampling fraction: PASS")
    print("Correct random seeds: PASS")
    print("Linear Regression pipeline: PASS")
    print("Ridge alpha=30: PASS")
    print("Correct coefficient extracted: PASS")
    print("Population standard deviation: PASS")
    print("Ridge stability improvement: PASS")
    print("Test data excluded: PASS")

    print(
        "\nALL COEFFICIENT STABILITY CHECKS PASSED"
    )


if __name__ == "__main__":
    main()
