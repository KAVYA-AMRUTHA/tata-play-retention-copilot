
import pandas as pd

from sklearn.model_selection import (
    GridSearchCV,
    StratifiedKFold,
    ParameterGrid
)

from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier

from src.config import RANDOM_STATE
from src.features import build_features
from src.data_split import split_data, get_xy
from src.churn_model import build_model


def tune_models(X_train, y_train):

    # Five-fold stratified cross-validation
    cv = StratifiedKFold(
        n_splits=5,
        shuffle=True,
        random_state=RANDOM_STATE
    )

    # Logistic Regression pipeline
    logistic_model = build_model(
        LogisticRegression(
            max_iter=1000
        )
    )

    logistic_grid = {
        "classifier__C": [
            0.01, 0.1, 1, 10, 100
        ]
    }

    # Random Forest pipeline
    forest_model = build_model(
        RandomForestClassifier(
            random_state=RANDOM_STATE
        )
    )

    forest_grid = {
        "classifier__n_estimators": [
            50, 100, 150
        ],

        "classifier__max_depth": [
            3, 4, 5, 6, 8
        ],

        "classifier__max_features": [
            3, 4, 5
        ]
    }

    # Verify grid sizes
    logistic_combinations = len(
        list(ParameterGrid(logistic_grid))
    )

    forest_combinations = len(
        list(ParameterGrid(forest_grid))
    )

    assert logistic_combinations == 5
    assert forest_combinations == 45

    print("\nGRID SEARCH CONFIGURATION")
    print("--------------------------")

    print("Cross-validation folds: 5")
    print("Scoring metric: F1")
    print("Random state:", RANDOM_STATE)
    print("Shuffle: True")

    print(
        "\nLogistic Regression combinations:",
        logistic_combinations
    )

    print(
        "Logistic Regression CV fits:",
        logistic_combinations * 5
    )

    print(
        "\nRandom Forest combinations:",
        forest_combinations
    )

    print(
        "Random Forest CV fits:",
        forest_combinations * 5
    )

    # Logistic Regression grid search
    logistic_search = GridSearchCV(
        estimator=logistic_model,
        param_grid=logistic_grid,
        scoring="f1",
        cv=cv,
        n_jobs=-1,
        refit=True,
        verbose=1,
        error_score="raise"
    )

    print("\nTuning Logistic Regression...")

    logistic_search.fit(
        X_train,
        y_train
    )

    # Random Forest grid search
    forest_search = GridSearchCV(
        estimator=forest_model,
        param_grid=forest_grid,
        scoring="f1",
        cv=cv,
        n_jobs=-1,
        refit=True,
        verbose=1,
        error_score="raise"
    )

    print("\nTuning Random Forest...")

    forest_search.fit(
        X_train,
        y_train
    )

    return logistic_search, forest_search


def print_search_results(name, search):

    best_index = search.best_index_

    best_std = search.cv_results_[
        "std_test_score"
    ][best_index]

    print("\n" + "=" * 65)
    print(name.upper() + " RESULTS")
    print("=" * 65)

    print("\nBest parameters:")

    for parameter, value in (
        search.best_params_.items()
    ):

        print(
            parameter.replace(
                "classifier__", ""
            ),
            ":",
            value
        )

    print(
        "\nBest mean CV F1:",
        round(search.best_score_, 3)
    )

    print(
        "CV F1 standard deviation:",
        round(best_std, 3)
    )

    results = pd.DataFrame(
        search.cv_results_
    )

    columns = [
        "params",
        "mean_test_score",
        "std_test_score",
        "rank_test_score"
    ]

    ranked_results = results[
        columns
    ].sort_values(
        "rank_test_score"
    )

    print("\nTOP 5 PARAMETER COMBINATIONS")
    print("----------------------------")

    print(
        ranked_results.head(5)
        .round(4)
        .to_string(index=False)
    )

    return {
        "Model": name,

        "Combinations": len(
            search.cv_results_["params"]
        ),

        "CV Fits": len(
            search.cv_results_["params"]
        ) * 5,

        "Best Mean CV F1": search.best_score_,

        "CV F1 Std": best_std
    }


def main():

    df = build_features()

    train_df, val_df, test_df = split_data(df)

    X_train, y_train = get_xy(train_df)

    print("=" * 70)
    print("PART B - HYPERPARAMETER TUNING")
    print("=" * 70)

    print("\nTraining rows:", len(X_train))
    print("Predictive features:", X_train.shape[1])

    logistic_search, forest_search = tune_models(
        X_train,
        y_train
    )

    logistic_result = print_search_results(
        "Logistic Regression",
        logistic_search
    )

    forest_result = print_search_results(
        "Random Forest",
        forest_search
    )

    summary = pd.DataFrame([
        logistic_result,
        forest_result
    ])

    print("\n" + "=" * 65)
    print("FINAL CROSS-VALIDATION COMPARISON")
    print("=" * 65)

    print(
        summary.round(3).to_string(
            index=False
        )
    )

    # Compare consistency across folds
    consistent_model = summary.loc[
        summary["CV F1 Std"].idxmin(),
        "Model"
    ]

    print(
        "\nMore consistent model:",
        consistent_model
    )

    print("\nREFERENCE CHECKPOINTS")
    print("---------------------")

    print("Logistic Regression best C: 100")
    print("Logistic Regression mean CV F1: ~0.507")
    print("Logistic Regression CV std: ~0.035")

    print("\nRandom Forest best n_estimators: 100")
    print("Random Forest best max_depth: 8")
    print("Random Forest best max_features: 5")
    print("Random Forest mean CV F1: ~0.434")
    print("Random Forest CV std: ~0.060")

    # Verify all parameter combinations
    assert len(
        logistic_search.cv_results_["params"]
    ) == 5

    assert len(
        forest_search.cv_results_["params"]
    ) == 45

    print("\nBoth grid searches used training rows only.")
    print("Preprocessing was fitted within each CV fold.")
    print("Validation and test sets were not used.")

    print("\nHYPERPARAMETER TUNING COMPLETED")


if __name__ == "__main__":
    main()
