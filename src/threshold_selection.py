
import numpy as np
import pandas as pd

from sklearn.metrics import (
    confusion_matrix,
    accuracy_score,
    precision_score,
    recall_score,
    f1_score
)

from src.config import (
    FALSE_NEGATIVE_COST,
    FALSE_POSITIVE_COST
)

from src.features import build_features
from src.data_split import split_data, get_xy
from src.model_tuning import tune_models


def calculate_metrics(y_true, probabilities, threshold):

    predictions = (
        probabilities >= threshold
    ).astype(int)

    tn, fp, fn, tp = confusion_matrix(
        y_true,
        predictions,
        labels=[0, 1]
    ).ravel()

    cost = (
        FALSE_NEGATIVE_COST * fn
        + FALSE_POSITIVE_COST * fp
    )

    return {
        "Threshold": threshold,
        "TN": int(tn),
        "FP": int(fp),
        "FN": int(fn),
        "TP": int(tp),

        "Accuracy": accuracy_score(
            y_true, predictions
        ),

        "Precision": precision_score(
            y_true,
            predictions,
            zero_division=0
        ),

        "Recall": recall_score(
            y_true,
            predictions,
            zero_division=0
        ),

        "F1": f1_score(
            y_true,
            predictions,
            zero_division=0
        ),

        "Cost": int(cost)
    }


def select_threshold(model, X_val, y_val):

    probabilities = model.predict_proba(
        X_val
    )[:, 1]

    thresholds = np.round(
        np.arange(0.10, 0.91, 0.05),
        2
    )

    results = []

    for threshold in thresholds:

        metrics = calculate_metrics(
            y_val,
            probabilities,
            threshold
        )

        results.append(metrics)

    results_df = pd.DataFrame(results)

    # Select the cheapest validation threshold
    best_index = results_df["Cost"].idxmin()

    best_result = results_df.loc[best_index]

    assert len(results_df) == 17

    return results_df, best_result



def select_final_model(models, X_val, y_val):
    """Select the fitted model and threshold using validation cost only."""

    validation_summary = []
    threshold_results = {}

    for name, model in models.items():

        results, best = select_threshold(
            model,
            X_val,
            y_val
        )

        threshold_results[name] = results

        validation_summary.append({
            "Model": name,
            "Best Threshold": float(best["Threshold"]),
            "Validation Cost": int(best["Cost"]),
            "Validation Recall": float(best["Recall"]),
            "Validation F1": float(best["F1"])
        })

    validation_results = pd.DataFrame(
        validation_summary
    )

    selected_index = validation_results[
        "Validation Cost"
    ].idxmin()

    selected_row = validation_results.loc[
        selected_index
    ]

    selected_name = str(selected_row["Model"])

    selected_threshold = float(
        selected_row["Best Threshold"]
    )

    return {
        "selected_name": selected_name,
        "selected_model": models[selected_name],
        "selected_threshold": selected_threshold,
        "validation_cost": int(
            selected_row["Validation Cost"]
        ),
        "validation_results": validation_results,
        "threshold_results": threshold_results
    }


def main():

    df = build_features()

    train_df, val_df, test_df = split_data(df)

    X_train, y_train = get_xy(train_df)
    X_val, y_val = get_xy(val_df)

    print("=" * 70)
    print("PART B - COST-SENSITIVE THRESHOLD SELECTION")
    print("=" * 70)

    print("\nTraining rows:", len(X_train))
    print("Validation rows:", len(X_val))

    # Reproduce the tuned models using training data
    logistic_search, forest_search = tune_models(
        X_train,
        y_train
    )

    models = {
        "Logistic Regression":
            logistic_search.best_estimator_,

        "Random Forest":
            forest_search.best_estimator_
    }

    # Select models and thresholds using validation only.
    selection = select_final_model(
        models,
        X_val,
        y_val
    )

    validation_results = selection["validation_results"]

    selected_thresholds = {
        row["Model"]: float(row["Best Threshold"])
        for _, row in validation_results.iterrows()
    }

    for name, results in selection["threshold_results"].items():

        print("\n" + "=" * 70)
        print(name.upper() + " - VALIDATION COST CURVE")
        print("=" * 70)

        columns = [
            "Threshold", "TN", "FP", "FN", "TP",
            "Precision", "Recall", "F1", "Cost"
        ]

        print(
            results[columns]
            .round(3)
            .to_string(index=False)
        )

        best = results.loc[results["Cost"].idxmin()]

        print("\nBest threshold:", float(best["Threshold"]))
        print("Minimum validation cost: INR", int(best["Cost"]))

    print("\n" + "=" * 70)
    print("VALIDATION MODEL COMPARISON")
    print("=" * 70)

    print(
        validation_results.round(3)
        .to_string(index=False)
    )

    selected_name = selection["selected_name"]
    selected_threshold = selection["selected_threshold"]

    print("\nSELECTED MODEL:", selected_name)

    print(
        "SELECTED THRESHOLD:",
        selected_threshold
    )

    print(
        "Selection based on minimum validation cost."
    )

    # Final test evaluation
    X_test, y_test = get_xy(test_df)

    print("\n" + "=" * 70)
    print("FINAL TEST SET EVALUATION")
    print("=" * 70)

    print("\nTest rows:", len(X_test))

    test_results = []

    for name, model in models.items():

        threshold = selected_thresholds[name]

        probabilities = model.predict_proba(
            X_test
        )[:, 1]

        metrics = calculate_metrics(
            y_test,
            probabilities,
            threshold
        )

        metrics["Model"] = name

        test_results.append(metrics)

    test_summary = pd.DataFrame(test_results)

    columns = [
        "Model",
        "Threshold",
        "TN",
        "FP",
        "FN",
        "TP",
        "Accuracy",
        "Precision",
        "Recall",
        "F1",
        "Cost"
    ]

    print(
        test_summary[columns]
        .round(3)
        .to_string(index=False)
    )

    # Business reference policies
    no_action_cost = int(
        (y_test == 1).sum()
        * FALSE_NEGATIVE_COST
    )

    offer_everyone_cost = int(
        (y_test == 0).sum()
        * FALSE_POSITIVE_COST
    )

    print("\nBUSINESS POLICY COMPARISON")
    print("--------------------------")

    print(
        "No action cost: INR",
        no_action_cost
    )

    print(
        "Offer everyone cost: INR",
        offer_everyone_cost
    )

    for result in test_results:

        print(
            result["Model"] + " cost: INR",
            result["Cost"]
        )

    selected_result = test_summary[
        test_summary["Model"] == selected_name
    ].iloc[0]

    selected_cost = int(
        selected_result["Cost"]
    )

    savings = no_action_cost - selected_cost

    savings_percentage = (
        savings / no_action_cost * 100
    )

    cost_percentage = (
        selected_cost / no_action_cost * 100
    )

    print("\nSELECTED MODEL BUSINESS IMPACT")
    print("------------------------------")

    print("Selected model:", selected_name)

    print("Threshold:", selected_threshold)

    print("Test cost: INR", selected_cost)

    print("Savings: INR", savings)

    print(
        "Savings percentage:",
        round(savings_percentage, 2),
        "%"
    )

    print(
        "Cost as percentage of no-action cost:",
        round(cost_percentage, 2),
        "%"
    )

    # Required acceptance criteria
    max_allowed_cost = 0.60 * no_action_cost

    cost_pass = (
        selected_cost <= max_allowed_cost
    )

    recall_pass = (
        selected_result["Recall"] >= 0.55
    )

    f1_pass = (
        selected_result["F1"] >= 0.50
    )

    print("\nACCEPTANCE CRITERIA")
    print("-------------------")

    print(
        "Cost <= INR 74160:",
        "PASS" if cost_pass else "FAIL"
    )

    print(
        "Recall >= 0.55:",
        "PASS" if recall_pass else "FAIL"
    )

    print(
        "F1 >= 0.50:",
        "PASS" if f1_pass else "FAIL"
    )

    print("\nModel and thresholds selected using validation only.")

    print(
        "Test data was not used for training, "
        "preprocessing fitting or threshold selection."
    )

    if cost_pass and recall_pass and f1_pass:

        print(
            "\nALL MODEL ACCEPTANCE CRITERIA PASSED"
        )

    else:

        print(
            "\nONE OR MORE ACCEPTANCE CRITERIA FAILED"
        )

    print("\nTHRESHOLD SELECTION AND EVALUATION COMPLETED")


if __name__ == "__main__":
    main()
