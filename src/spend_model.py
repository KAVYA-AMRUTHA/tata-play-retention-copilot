
import numpy as np
import pandas as pd

from itertools import combinations

from sklearn.model_selection import (
    train_test_split,
    GridSearchCV,
    cross_val_score
)

from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline

from sklearn.linear_model import (
    LinearRegression,
    Ridge,
    Lasso
)

from sklearn.metrics import (
    r2_score,
    mean_absolute_error,
    mean_squared_error
)

from src.config import CLEAN_DIR, RANDOM_STATE


CORRELATION_FEATURES = [
    "hours_watched_per_week",
    "hd_hours_per_week",
    "sports_hours_per_week",
    "channels_watched"
]


SPEND_FEATURES = [
    "monthly_recharge_inr",
    "tenure_months",
    "hours_watched_per_week",
    "hd_hours_per_week",
    "sports_hours_per_week",
    "channels_watched",
    "support_calls_90d"
]


SPEND_TARGET = "next_cycle_recharge_inr"


ALPHA_GRID = [
    0.001,
    0.01,
    0.1,
    0.5,
    1,
    2,
    3,
    10,
    30,
    100
]


def analyse_correlations(subscribers):

    correlation_matrix = subscribers[
        CORRELATION_FEATURES
    ].corr()

    print("\nCORRELATION MATRIX")
    print("-------------------")

    print(
        correlation_matrix.round(4).to_string()
    )

    high_correlations = []

    for feature1, feature2 in combinations(
        CORRELATION_FEATURES, 2
    ):

        correlation = correlation_matrix.loc[
            feature1, feature2
        ]

        if abs(correlation) > 0.9:

            high_correlations.append({
                "Feature 1": feature1,
                "Feature 2": feature2,
                "Correlation": correlation
            })

    high_corr_df = pd.DataFrame(
        high_correlations
    )

    print("\nHIGHLY CORRELATED FEATURE PAIRS")
    print("--------------------------------")

    print(
        high_corr_df.round(4)
        .to_string(index=False)
    )

    print(
        "\nPairs with absolute correlation > 0.9:",
        len(high_corr_df)
    )

    print(
        "Sports hours and channels correlation:",
        round(
            correlation_matrix.loc[
                "sports_hours_per_week",
                "channels_watched"
            ],
            4
        )
    )

    assert len(high_corr_df) == 5

    return correlation_matrix, high_corr_df


def prepare_spend_data():

    subscribers = pd.read_csv(
        CLEAN_DIR / "subscribers.csv"
    )

    stayed = subscribers[
        subscribers["churned"] == 0
    ].copy()

    assert len(stayed) == 1886

    X = stayed[SPEND_FEATURES].copy()

    y = stayed[SPEND_TARGET].copy()

    assert X.isna().sum().sum() == 0
    assert y.isna().sum() == 0

    assert SPEND_TARGET not in X.columns
    assert "churned" not in X.columns

    X_train, X_test, y_train, y_test = (
        train_test_split(
            X,
            y,
            test_size=0.2,
            random_state=RANDOM_STATE
        )
    )

    assert len(X_train) == 1508
    assert len(X_test) == 378

    return X_train, X_test, y_train, y_test


def build_spend_pipeline(model):

    return Pipeline([
        ("scaler", StandardScaler()),
        ("regressor", model)
    ])


def tune_spend_models(X_train, y_train):

    # Ordinary Linear Regression

    linear_model = build_spend_pipeline(
        LinearRegression()
    )

    linear_cv_scores = cross_val_score(
        linear_model,
        X_train,
        y_train,
        cv=5,
        scoring="r2"
    )

    linear_model.fit(
        X_train,
        y_train
    )

    # Ridge Regression

    ridge_model = build_spend_pipeline(
        Ridge()
    )

    ridge_search = GridSearchCV(
        estimator=ridge_model,
        param_grid={
            "regressor__alpha": ALPHA_GRID
        },
        cv=5,
        scoring="r2",
        n_jobs=-1,
        refit=True,
        error_score="raise"
    )

    print("\nTuning Ridge Regression...")

    ridge_search.fit(
        X_train,
        y_train
    )

    # Lasso Regression

    lasso_model = build_spend_pipeline(
        Lasso(max_iter=10000)
    )

    lasso_search = GridSearchCV(
        estimator=lasso_model,
        param_grid={
            "regressor__alpha": ALPHA_GRID
        },
        cv=5,
        scoring="r2",
        n_jobs=-1,
        refit=True,
        error_score="raise"
    )

    print("\nTuning Lasso Regression...")

    lasso_search.fit(
        X_train,
        y_train
    )

    models = {
        "Linear Regression": linear_model,

        "Ridge": ridge_search.best_estimator_,

        "Lasso": lasso_search.best_estimator_
    }

    cv_results = {
        "Linear Regression": {
            "Alpha": None,
            "CV R2": linear_cv_scores.mean(),
            "CV Std": linear_cv_scores.std()
        },

        "Ridge": {
            "Alpha":
                ridge_search.best_params_[
                    "regressor__alpha"
                ],

            "CV R2": ridge_search.best_score_,

            "CV Std":
                ridge_search.cv_results_[
                    "std_test_score"
                ][ridge_search.best_index_]
        },

        "Lasso": {
            "Alpha":
                lasso_search.best_params_[
                    "regressor__alpha"
                ],

            "CV R2": lasso_search.best_score_,

            "CV Std":
                lasso_search.cv_results_[
                    "std_test_score"
                ][lasso_search.best_index_]
        }
    }

    return (
        models,
        cv_results,
        ridge_search,
        lasso_search
    )


def evaluate_spend_models(
    models,
    cv_results,
    X_test,
    y_test
):

    results = []

    for name, model in models.items():

        predictions = model.predict(X_test)

        results.append({
            "Model": name,

            "Best Alpha":
                cv_results[name]["Alpha"],

            "CV R2":
                cv_results[name]["CV R2"],

            "CV Std":
                cv_results[name]["CV Std"],

            "Test R2":
                r2_score(
                    y_test,
                    predictions
                ),

            "MAE":
                mean_absolute_error(
                    y_test,
                    predictions
                ),

            "RMSE":
                np.sqrt(
                    mean_squared_error(
                        y_test,
                        predictions
                    )
                )
        })

    return pd.DataFrame(results)


def print_grid_results(name, search):

    results = pd.DataFrame({
        "Alpha":
            search.cv_results_[
                "param_regressor__alpha"
            ],

        "Mean CV R2":
            search.cv_results_[
                "mean_test_score"
            ],

        "CV Std":
            search.cv_results_[
                "std_test_score"
            ],

        "Rank":
            search.cv_results_[
                "rank_test_score"
            ]
    })

    print(f"\n{name.upper()} GRID SEARCH RESULTS")
    print("-" * 40)

    print(
        results.round(6)
        .to_string(index=False)
    )

    print(
        "\nBest parameters:",
        search.best_params_
    )

    print(
        "Best mean CV R2:",
        round(search.best_score_, 6)
    )


def main():

    print("=" * 70)
    print("PART C - COLLINEARITY AND SPEND MODEL")
    print("=" * 70)

    subscribers = pd.read_csv(
        CLEAN_DIR / "subscribers.csv"
    )

    analyse_correlations(subscribers)

    X_train, X_test, y_train, y_test = (
        prepare_spend_data()
    )

    print("\nSPEND MODEL DATASET")
    print("--------------------")

    print("Total subscribers:", len(subscribers))

    print(
        "Stayed subscribers:",
        len(X_train) + len(X_test)
    )

    print(
        "Excluded churned subscribers:",
        int(subscribers["churned"].sum())
    )

    print("Training rows:", len(X_train))
    print("Test rows:", len(X_test))

    print("Predictive features:", len(SPEND_FEATURES))

    print("Target:", SPEND_TARGET)

    print("\nPREDICTIVE FEATURES")
    print("--------------------")

    for feature in SPEND_FEATURES:
        print(feature)

    print("\nTARGET SUMMARY")
    print("---------------")

    print(
        pd.concat([y_train, y_test])
        .describe()
        .round(4)
    )

    print("\nGRID SEARCH CONFIGURATION")
    print("--------------------------")

    print("Cross-validation folds: 5")
    print("Scoring: R2")
    print("Alpha grid:", ALPHA_GRID)
    print("Ridge combinations:", len(ALPHA_GRID))
    print("Lasso combinations:", len(ALPHA_GRID))
    print("Ridge CV fits:", len(ALPHA_GRID) * 5)
    print("Lasso CV fits:", len(ALPHA_GRID) * 5)

    (
        models,
        cv_results,
        ridge_search,
        lasso_search
    ) = tune_spend_models(
        X_train,
        y_train
    )

    print_grid_results(
        "Ridge",
        ridge_search
    )

    print_grid_results(
        "Lasso",
        lasso_search
    )

    results = evaluate_spend_models(
        models,
        cv_results,
        X_test,
        y_test
    )

    print("\nFINAL REGRESSION MODEL COMPARISON")
    print("----------------------------------")

    print(
        results.round(6)
        .to_string(index=False)
    )

    # Extract standardised coefficients

    coefficients = pd.DataFrame({
        "Feature": SPEND_FEATURES
    })

    for name, model in models.items():

        coefficients[name] = (
            model.named_steps["regressor"].coef_
        )

    print("\nSTANDARDISED MODEL COEFFICIENTS")
    print("--------------------------------")

    print(
        coefficients.round(6)
        .to_string(index=False)
    )

    # Identify exactly zero Lasso coefficients

    zero_features = coefficients.loc[
        coefficients["Lasso"] == 0,
        "Feature"
    ].tolist()

    retained_features = coefficients.loc[
        coefficients["Lasso"] != 0,
        "Feature"
    ].tolist()

    print("\nLASSO FEATURE SELECTION")
    print("------------------------")

    print(
        "Number of zero coefficients:",
        len(zero_features)
    )

    print("\nRemoved features:")

    for feature in zero_features:
        print("-", feature)

    print("\nRetained features:")

    for feature in retained_features:
        print("-", feature)

    print(
        "\nNumber of retained features:",
        len(retained_features)
    )

    print("\nMODEL INTERCEPTS")
    print("-----------------")

    for name, model in models.items():

        print(
            name,
            ":",
            round(
                model.named_steps[
                    "regressor"
                ].intercept_,
                6
            )
        )

    # Verify model results

    assert len(results) == 3

    assert len(SPEND_FEATURES) == 7

    assert len(ALPHA_GRID) == 10

    assert len(
        ridge_search.cv_results_["params"]
    ) == 10

    assert len(
        lasso_search.cv_results_["params"]
    ) == 10

    assert np.isfinite(
        results[
            ["Test R2", "MAE", "RMSE"]
        ].to_numpy()
    ).all()

    assert len(zero_features) + len(
        retained_features
    ) == 7

    print("\nFINAL VALIDATION")
    print("----------------")

    print("Five highly correlated pairs: PASS")
    print("1886 stayed subscribers: PASS")
    print("1508 training rows: PASS")
    print("378 test rows: PASS")
    print("Seven predictive features: PASS")
    print("Three regression pipelines: PASS")
    print("Ridge grid search: PASS")
    print("Lasso grid search: PASS")
    print("Regression metrics generated: PASS")
    print("Lasso coefficient analysis: PASS")

    print(
        "Preprocessing and tuning used "
        "training data only."
    )

    print(
        "\nSPEND MODEL EXPERIMENTS COMPLETED"
    )


if __name__ == "__main__":
    main()
