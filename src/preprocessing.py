
import numpy as np

from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler, OneHotEncoder

from src.config import (
    NUMERIC_FEATURES,
    CATEGORICAL_FEATURES
)

from src.features import build_features
from src.data_split import split_data, get_xy


def build_preprocessor(
    numeric_features=None,
    categorical_features=None
):

    if numeric_features is None:
        numeric_features = NUMERIC_FEATURES.copy()

    if categorical_features is None:
        categorical_features = CATEGORICAL_FEATURES.copy()

    # Numerical preprocessing
    numeric_pipeline = Pipeline([
        (
            "imputer",
            SimpleImputer(strategy="median")
        ),
        (
            "scaler",
            StandardScaler()
        )
    ])

    # Categorical preprocessing
    categorical_pipeline = Pipeline([
        (
            "imputer",
            SimpleImputer(strategy="most_frequent")
        ),
        (
            "encoder",
            OneHotEncoder(handle_unknown="ignore")
        )
    ])

    # Combine both pipelines
    preprocessor = ColumnTransformer([
        (
            "num",
            numeric_pipeline,
            numeric_features
        ),
        (
            "cat",
            categorical_pipeline,
            categorical_features
        )
    ])

    return preprocessor


def main():

    df = build_features()

    train_df, val_df, test_df = split_data(df)

    X_train, y_train = get_xy(train_df)
    X_val, y_val = get_xy(val_df)

    preprocessor = build_preprocessor()

    # Fit only on training data
    X_train_transformed = preprocessor.fit_transform(
        X_train
    )

    # Transform validation data without fitting
    X_val_transformed = preprocessor.transform(
        X_val
    )

    print("=" * 65)
    print("PART B - PREPROCESSING PIPELINE")
    print("=" * 65)

    print("\nBEFORE PREPROCESSING")
    print("--------------------")

    print("Training shape:", X_train.shape)
    print("Validation shape:", X_val.shape)

    print("\nTraining missing values:")
    print(X_train.isna().sum())

    print("\nAFTER PREPROCESSING")
    print("-------------------")

    print(
        "Transformed training shape:",
        X_train_transformed.shape
    )

    print(
        "Transformed validation shape:",
        X_val_transformed.shape
    )

    # Extract fitted numerical pipeline
    numeric_pipeline = (
        preprocessor.named_transformers_["num"]
    )

    imputer = numeric_pipeline.named_steps["imputer"]
    scaler = numeric_pipeline.named_steps["scaler"]

    age_index = NUMERIC_FEATURES.index("age")

    tenure_index = NUMERIC_FEATURES.index(
        "tenure_months"
    )

    learned_age_median = imputer.statistics_[age_index]

    learned_tenure_mean = scaler.mean_[tenure_index]

    full_tenure_mean = df["tenure_months"].mean()

    print("\nLEARNED PREPROCESSING STATISTICS")
    print("--------------------------------")

    print(
        "Learned median age:",
        learned_age_median
    )

    print(
        "Training tenure mean:",
        round(learned_tenure_mean, 6)
    )

    print(
        "Full-data tenure mean:",
        round(full_tenure_mean, 6)
    )

    print(
        "Output feature count:",
        X_train_transformed.shape[1]
    )

    # Feature names
    feature_names = preprocessor.get_feature_names_out()

    print("\nTRANSFORMED FEATURE NAMES")
    print("-------------------------")

    for index, name in enumerate(
        feature_names, start=1
    ):
        print(f"{index}. {name}")

    # Convert sparse output if necessary
    if hasattr(X_train_transformed, "toarray"):
        train_array = X_train_transformed.toarray()
    else:
        train_array = np.asarray(X_train_transformed)

    if hasattr(X_val_transformed, "toarray"):
        val_array = X_val_transformed.toarray()
    else:
        val_array = np.asarray(X_val_transformed)

    train_missing = np.isnan(train_array).sum()
    val_missing = np.isnan(val_array).sum()

    print("\nMISSING VALUE VALIDATION")
    print("------------------------")

    print(
        "Missing values after training transform:",
        train_missing
    )

    print(
        "Missing values after validation transform:",
        val_missing
    )

    # Validation checks
    assert train_missing == 0
    assert val_missing == 0

    assert X_train_transformed.shape[0] == 1440
    assert X_val_transformed.shape[0] == 480

    assert (
        X_train_transformed.shape[1]
        == X_val_transformed.shape[1]
    )

    assert np.isclose(
        learned_age_median,
        X_train["age"].median()
    )

    assert np.isclose(
        learned_tenure_mean,
        X_train["tenure_months"].mean()
    )

    print("\nPreprocessor fitted on training data only.")
    print("Test data has not been transformed or evaluated.")

    print("\nALL PREPROCESSING CHECKS PASSED")


if __name__ == "__main__":
    main()
