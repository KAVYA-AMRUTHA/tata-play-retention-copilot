
import pandas as pd

from sklearn.pipeline import Pipeline
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, f1_score

from src.config import (
    NUMERIC_FEATURES,
    CATEGORICAL_FEATURES,
    FEATURE_COLUMNS,
    LEAKAGE_COLUMNS,
    RANDOM_STATE,
    TARGET
)

from src.features import build_features
from src.data_split import split_data
from src.preprocessing import build_preprocessor


def run_experiment(
    train_df,
    val_df,
    include_leakage=False
):

    numeric_features = NUMERIC_FEATURES.copy()

    categorical_features = (
        CATEGORICAL_FEATURES.copy()
    )

    if include_leakage:

        numeric_features.append(
            "next_cycle_recharge_inr"
        )

        categorical_features.append(
            "closure_request_logged"
        )

    features = (
        numeric_features + categorical_features
    )

    X_train = train_df[features].copy()
    y_train = train_df[TARGET].copy()

    X_val = val_df[features].copy()
    y_val = val_df[TARGET].copy()

    preprocessor = build_preprocessor(
        numeric_features=numeric_features,
        categorical_features=categorical_features
    )

    model = Pipeline([
        ("preprocessor", preprocessor),
        (
            "classifier",
            RandomForestClassifier(
                n_estimators=100,
                random_state=RANDOM_STATE
            )
        )
    ])

    # Fit only on training data
    model.fit(X_train, y_train)

    # Evaluate only on validation data
    predictions = model.predict(X_val)

    accuracy = accuracy_score(
        y_val, predictions
    )

    churn_f1 = f1_score(
        y_val, predictions,
        pos_label=1
    )

    return {
        "Experiment": (
            "With leakage"
            if include_leakage
            else "Without leakage"
        ),
        "Features": len(features),
        "Accuracy": accuracy,
        "Churn F1": churn_f1
    }


def main():

    df = build_features()

    train_df, val_df, test_df = split_data(df)

    print("=" * 65)
    print("PART B - DATA LEAKAGE EXPERIMENT")
    print("=" * 65)

    print("\nLEAKAGE COLUMNS")
    print("---------------")

    for column in LEAKAGE_COLUMNS:
        print(column)

    print("\nTraining rows:", len(train_df))
    print("Validation rows:", len(val_df))

    print("\nRunning experiment with leakage...")

    with_leakage = run_experiment(
        train_df,
        val_df,
        include_leakage=True
    )

    print("Running experiment without leakage...")

    without_leakage = run_experiment(
        train_df,
        val_df,
        include_leakage=False
    )

    results = pd.DataFrame([
        with_leakage,
        without_leakage
    ])

    print("\nVALIDATION RESULTS")
    print("------------------")

    print(
        results.round(3).to_string(index=False)
    )

    accuracy_difference = (
        with_leakage["Accuracy"]
        - without_leakage["Accuracy"]
    )

    f1_difference = (
        with_leakage["Churn F1"]
        - without_leakage["Churn F1"]
    )

    print("\nIMPACT OF DATA LEAKAGE")
    print("----------------------")

    print(
        "Accuracy inflation:",
        round(accuracy_difference, 3)
    )

    print(
        "F1 inflation:",
        round(f1_difference, 3)
    )

    print("\nREFERENCE COMPARISON")
    print("--------------------")

    print("With leakage reference accuracy: 0.983")
    print("With leakage reference F1: 0.961")

    print("Without leakage reference accuracy: ~0.82")
    print("Without leakage reference F1: ~0.51")

    assert with_leakage["Features"] == 18
    assert without_leakage["Features"] == 16

    assert not set(LEAKAGE_COLUMNS).intersection(
        FEATURE_COLUMNS
    )

    print("\nTest data was not used in either experiment.")

    print(
        "Leakage columns will be excluded "
        "from all production models."
    )

    print("\nDATA LEAKAGE EXPERIMENT COMPLETED")


if __name__ == "__main__":
    main()
