
import numpy as np
import pandas as pd
import joblib


from src.config import (
    OUTPUT_DIR,
    RANDOM_STATE,
    ID_COLUMN,
    TARGET
)

from src.features import build_features
from src.data_split import split_data, get_xy
from src.model_tuning import tune_models
from src.threshold_selection import (
    select_final_model,
    calculate_metrics
)


def main():

    df = build_features()

    train_df, val_df, test_df = split_data(df)

    X_train, y_train = get_xy(train_df)
    X_val, y_val = get_xy(val_df)

    print("=" * 70)
    print("PART B - MODEL EXPLAINABILITY AND PERSISTENCE")
    print("=" * 70)

    # Tune both models using training data only.
    logistic_search, forest_search = tune_models(
        X_train,
        y_train
    )

    logistic_model = logistic_search.best_estimator_
    forest_model = forest_search.best_estimator_

    models = {
        "Logistic Regression": logistic_model,
        "Random Forest": forest_model
    }

    # Select the final fitted model using validation data only.
    selection = select_final_model(
        models,
        X_val,
        y_val
    )

    print("\nBEST LOGISTIC REGRESSION PARAMETERS")
    print(logistic_search.best_params_)

    print("\nBEST RANDOM FOREST PARAMETERS")
    print(forest_search.best_params_)

    print("\nVALIDATION MODEL COMPARISON")
    print(
        selection["validation_results"]
        .round(4)
        .to_string(index=False)
    )

    # RANDOM FOREST FEATURE IMPORTANCE

    forest_feature_names = (
        forest_model
        .named_steps["preprocessor"]
        .get_feature_names_out()
    )

    forest_importances = (
        forest_model
        .named_steps["classifier"]
        .feature_importances_
    )

    importance_df = pd.DataFrame({
        "Feature": forest_feature_names,
        "Importance": forest_importances
    })

    importance_df = importance_df.sort_values(
        "Importance",
        ascending=False
    ).reset_index(drop=True)

    print("\nTOP 5 RANDOM FOREST FEATURES")
    print("-----------------------------")

    print(
        importance_df.head(5)
        .round(6)
        .to_string(index=False)
    )

    # LOGISTIC REGRESSION COEFFICIENTS

    logistic_feature_names = (
        logistic_model
        .named_steps["preprocessor"]
        .get_feature_names_out()
    )

    coefficients = (
        logistic_model
        .named_steps["classifier"]
        .coef_[0]
    )

    coefficient_df = pd.DataFrame({
        "Feature": logistic_feature_names,
        "Coefficient": coefficients
    })

    required_features = [
        "num__support_calls_90d",
        "num__tenure_months",
        "num__n_failed_6m"
    ]

    selected_coefficients = coefficient_df[
        coefficient_df["Feature"].isin(
            required_features
        )
    ].copy()

    selected_coefficients["Sign"] = np.where(
        selected_coefficients["Coefficient"] > 0,
        "Positive",
        np.where(
            selected_coefficients["Coefficient"] < 0,
            "Negative",
            "Zero"
        )
    )

    print("\nLOGISTIC REGRESSION COEFFICIENTS")
    print("--------------------------------")

    print(
        selected_coefficients.round(6)
        .to_string(index=False)
    )

    # Use the actual validation-selected fitted pipeline.
    selected_model = selection["selected_model"]
    selected_threshold = selection["selected_threshold"]

    # Store the validation-selected threshold
    # alongside the fitted pipeline.
    selected_model.decision_threshold_ = (
        selected_threshold
    )

    print("\nSELECTED MODEL")
    print("--------------")

    print("Model:", selection["selected_name"])

    selected_search = (
        logistic_search
        if selection["selected_name"] == "Logistic Regression"
        else forest_search
    )

    print("Best parameters:", selected_search.best_params_)
    print("Random state:", RANDOM_STATE)
    print("Decision threshold:", selected_threshold)
    print("Validation cost:", selection["validation_cost"])

    # Access test features only after model selection is complete.
    X_test, y_test = get_xy(test_df)

    # Generate test probabilities using fixed model
    original_probabilities = (
        selected_model.predict_proba(X_test)[:, 1]
    )

    original_predictions = (
        original_probabilities >= selected_threshold
    ).astype(int)

    # Ensure output directory exists
    OUTPUT_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    # Save complete fitted pipeline
    model_path = OUTPUT_DIR / "churn_model.joblib"

    joblib.dump(
        selected_model,
        model_path
    )

    print("\nMODEL SAVED SUCCESSFULLY")
    print("------------------------")
    print("Path:", model_path)

    print(
        "File size:",
        model_path.stat().st_size,
        "bytes"
    )

    # Reload model
    loaded_model = joblib.load(
        model_path
    )

    loaded_threshold = (
        loaded_model.decision_threshold_
    )

    loaded_probabilities = (
        loaded_model.predict_proba(X_test)[:, 1]
    )

    loaded_predictions = (
        loaded_probabilities >= loaded_threshold
    ).astype(int)

    probabilities_match = np.array_equal(
        original_probabilities,
        loaded_probabilities
    )

    predictions_match = np.array_equal(
        original_predictions,
        loaded_predictions
    )

    default_predictions_match = np.array_equal(
        selected_model.predict(X_test),
        loaded_model.predict(X_test)
    )

    print("\nMODEL RELOAD VERIFICATION")
    print("--------------------------")

    print(
        "Probabilities identical:",
        probabilities_match
    )

    print(
        "Threshold-based predictions identical:",
        predictions_match
    )

    print(
        "Default predictions identical:",
        default_predictions_match
    )

    print(
        "Reloaded threshold:",
        loaded_threshold
    )

    assert probabilities_match
    assert predictions_match
    assert default_predictions_match

    assert loaded_threshold == selected_threshold

    # Verify reproduction of Step 16 predictions
    actual = y_test.to_numpy()

    tn = int(
        ((actual == 0) & (loaded_predictions == 0)).sum()
    )

    fp = int(
        ((actual == 0) & (loaded_predictions == 1)).sum()
    )

    fn = int(
        ((actual == 1) & (loaded_predictions == 0)).sum()
    )

    tp = int(
        ((actual == 1) & (loaded_predictions == 1)).sum()
    )

    print("\nTEST CONFUSION MATRIX CHECK")
    print("--------------------------")

    print("TN:", tn)
    print("FP:", fp)
    print("FN:", fn)
    print("TP:", tp)

    assert tn + fp + fn + tp == len(y_test)

    metrics = calculate_metrics(
        y_test,
        loaded_probabilities,
        loaded_threshold
    )

    from src.config import FALSE_NEGATIVE_COST

    no_action_cost = int(
        (y_test == 1).sum() * FALSE_NEGATIVE_COST
    )

    cost_pass = metrics["Cost"] <= 0.60 * no_action_cost
    recall_pass = metrics["Recall"] >= 0.55
    f1_pass = metrics["F1"] >= 0.50

    print("\nOFFICIAL ACCEPTANCE CRITERIA")
    print("Test accuracy:", round(metrics["Accuracy"], 6))
    print("Test cost:", metrics["Cost"])
    print("Test recall:", round(metrics["Recall"], 6))
    print("Test F1:", round(metrics["F1"], 6))

    print("Cost criterion:", "PASS" if cost_pass else "FAIL")
    print("Recall criterion:", "PASS" if recall_pass else "FAIL")
    print("F1 criterion:", "PASS" if f1_pass else "FAIL")

    assert cost_pass
    assert recall_pass
    assert f1_pass

    # GENERATE TEST SCORES

    test_scores = pd.DataFrame({
        "subscriber_id":
            test_df[ID_COLUMN].to_numpy(),

        "churn_probability":
            loaded_probabilities,

        "churned":
            test_df[TARGET].to_numpy()
    })

    scores_path = OUTPUT_DIR / "test_scores.csv"

    test_scores.to_csv(
        scores_path,
        index=False
    )

    print("\nTEST SCORES GENERATED")
    print("---------------------")

    print("Path:", scores_path)

    print("Shape:", test_scores.shape)

    print(
        "Columns:",
        test_scores.columns.tolist()
    )

    print(
        "Unique subscribers:",
        test_scores["subscriber_id"].nunique()
    )

    print(
        "Actual churners:",
        test_scores["churned"].sum()
    )

    print(
        "Predicted churners:",
        loaded_predictions.sum()
    )

    print("\nFIRST 10 TEST SCORES")
    print("--------------------")

    print(
        test_scores.head(10)
        .round(6)
        .to_string(index=False)
    )

    print("\nCHURN PROBABILITY SUMMARY")
    print("-------------------------")

    print(
        test_scores["churn_probability"]
        .describe()
        .round(6)
    )

    # Verify saved CSV
    saved_scores = pd.read_csv(scores_path)

    assert saved_scores.shape == (480, 3)

    assert saved_scores.columns.tolist() == [
        "subscriber_id",
        "churn_probability",
        "churned"
    ]

    assert saved_scores["subscriber_id"].is_unique

    assert saved_scores["churned"].sum() == 103

    assert saved_scores.isna().sum().sum() == 0

    assert saved_scores[
        "churn_probability"
    ].between(0, 1).all()

    assert np.allclose(
        saved_scores["churn_probability"],
        original_probabilities
    )

    assert model_path.exists()
    assert scores_path.exists()

    print("\nFINAL VALIDATION")
    print("----------------")

    print("Model saved: PASS")
    print("Model reload: PASS")
    print("Prediction reproduction: PASS")
    print("480 test scores: PASS")
    print("Required CSV columns: PASS")
    print("Unique subscriber IDs: PASS")
    print("Probability range: PASS")
    print("Missing values: PASS")

    print(
        "\nNo test rows were used for model fitting "
        "or threshold selection."
    )

    print(
        "\nALL MODEL PERSISTENCE CHECKS PASSED"
    )


if __name__ == "__main__":
    main()
