
import pandas as pd

from sklearn.dummy import DummyClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.pipeline import Pipeline

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score
)

from src.config import RANDOM_STATE
from src.features import build_features
from src.data_split import split_data, get_xy
from src.preprocessing import build_preprocessor


def build_model(classifier):

    return Pipeline([
        ("preprocessor", build_preprocessor()),
        ("classifier", classifier)
    ])


def evaluate_model(
    name,
    model,
    X_train,
    y_train,
    X_val,
    y_val
):

    # Train the complete pipeline
    model.fit(X_train, y_train)

    # Generate predictions
    train_predictions = model.predict(X_train)
    val_predictions = model.predict(X_val)

    return {
        "Model": name,

        "Train Accuracy": accuracy_score(
            y_train, train_predictions
        ),

        "Validation Accuracy": accuracy_score(
            y_val, val_predictions
        ),

        "Precision": precision_score(
            y_val,
            val_predictions,
            zero_division=0
        ),

        "Recall": recall_score(
            y_val,
            val_predictions,
            zero_division=0
        ),

        "Churn F1": f1_score(
            y_val,
            val_predictions,
            zero_division=0
        )
    }


def run_baseline_models(
    X_train,
    y_train,
    X_val,
    y_val
):

    models = {

        "Majority Baseline": DummyClassifier(
            strategy="most_frequent"
        ),

        "Logistic Regression": LogisticRegression(
            max_iter=1000
        ),

        "Decision Tree": DecisionTreeClassifier(
            random_state=RANDOM_STATE
        ),

        "Random Forest": RandomForestClassifier(
            n_estimators=100,
            random_state=RANDOM_STATE
        )
    }

    results = []

    for name, classifier in models.items():

        print(f"Training {name}...")

        model = build_model(classifier)

        result = evaluate_model(
            name,
            model,
            X_train,
            y_train,
            X_val,
            y_val
        )

        results.append(result)

    return pd.DataFrame(results)


def run_depth_experiment(
    X_train,
    y_train,
    X_val,
    y_val
):

    results = []

    for depth in range(1, 11):

        model = build_model(
            DecisionTreeClassifier(
                max_depth=depth,
                random_state=RANDOM_STATE
            )
        )

        model.fit(X_train, y_train)

        train_predictions = model.predict(X_train)

        val_predictions = model.predict(X_val)

        results.append({

            "Max Depth": depth,

            "Train Accuracy": accuracy_score(
                y_train,
                train_predictions
            ),

            "Validation F1": f1_score(
                y_val,
                val_predictions,
                zero_division=0
            )
        })

    return pd.DataFrame(results)


def main():

    df = build_features()

    train_df, val_df, test_df = split_data(df)

    X_train, y_train = get_xy(train_df)

    X_val, y_val = get_xy(val_df)

    print("=" * 70)
    print("PART B - BASELINE AND MODEL TRAINING")
    print("=" * 70)

    print("\nTraining rows:", len(X_train))
    print("Validation rows:", len(X_val))
    print("Predictive features:", X_train.shape[1])

    print("\nTRAINING MODELS")
    print("---------------")

    model_results = run_baseline_models(
        X_train,
        y_train,
        X_val,
        y_val
    )

    print("\nMODEL COMPARISON")
    print("----------------")

    print(
        model_results.round(3).to_string(
            index=False
        )
    )

    print("\nDECISION TREE DEPTH EXPERIMENT")
    print("------------------------------")

    depth_results = run_depth_experiment(
        X_train,
        y_train,
        X_val,
        y_val
    )

    print(
        depth_results.round(3).to_string(
            index=False
        )
    )

    # Identify best depth using validation F1
    best_index = depth_results[
        "Validation F1"
    ].idxmax()

    best_depth = depth_results.loc[best_index]

    print("\nBEST DECISION TREE DEPTH")
    print("------------------------")

    print(
        "Best max_depth:",
        int(best_depth["Max Depth"])
    )

    print(
        "Best validation F1:",
        round(best_depth["Validation F1"], 3)
    )

    print(
        "Training accuracy at best depth:",
        round(best_depth["Train Accuracy"], 3)
    )

    print("\nREFERENCE CHECKPOINTS")
    print("---------------------")

    print("Baseline accuracy: 0.785")
    print("Baseline churn F1: 0.000")

    print("Logistic Regression accuracy: ~0.833")
    print("Logistic Regression precision: ~0.646")
    print("Logistic Regression recall: ~0.495")
    print("Logistic Regression F1: ~0.560")

    print("Decision Tree training accuracy: 1.000")
    print("Decision Tree validation F1: ~0.46")

    print("Random Forest training accuracy: 1.000")
    print("Random Forest validation F1: ~0.51")

    print("\nDepth 1 training accuracy: ~0.815")
    print("Depth 10 training accuracy: ~0.957")
    print("Best depth: between 5 and 7")
    print("Best validation F1: ~0.545")
    print("Depth 10 validation F1: ~0.44")

    # Basic structural checks
    assert len(model_results) == 4
    assert len(depth_results) == 10

    assert model_results.iloc[0]["Churn F1"] == 0

    print("\nAll models contain preprocessing pipelines.")
    print("Leakage columns are excluded.")
    print("Test data has not been evaluated.")

    print("\nBASELINE AND MODEL EXPERIMENTS COMPLETED")


if __name__ == "__main__":
    main()
