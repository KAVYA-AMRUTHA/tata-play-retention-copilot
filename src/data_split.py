
import pandas as pd
from sklearn.model_selection import train_test_split

from src.features import build_features

from src.config import (
    RANDOM_STATE,
    TEST_SIZE,
    VALIDATION_SIZE,
    FEATURE_COLUMNS,
    LEAKAGE_COLUMNS,
    TARGET,
    ID_COLUMN
)


def split_data(df=None):

    if df is None:
        df = build_features()

    # First split: 80% remaining and 20% test
    remaining_df, test_df = train_test_split(
        df,
        test_size=TEST_SIZE,
        stratify=df[TARGET],
        random_state=RANDOM_STATE
    )

    # Second split: 60% training and 20% validation
    train_df, val_df = train_test_split(
        remaining_df,
        test_size=VALIDATION_SIZE,
        stratify=remaining_df[TARGET],
        random_state=RANDOM_STATE
    )

    return train_df, val_df, test_df


def get_xy(df):

    X = df[FEATURE_COLUMNS].copy()
    y = df[TARGET].copy()

    return X, y


def main():

    df = build_features()

    train_df, val_df, test_df = split_data(df)

    X_train, y_train = get_xy(train_df)
    X_val, y_val = get_xy(val_df)
    X_test, y_test = get_xy(test_df)

    print("=" * 65)
    print("PART B - DATA SPLITTING")
    print("=" * 65)

    # Dataset distribution
    summary = []

    for name, dataset in [
        ("Training", train_df),
        ("Validation", val_df),
        ("Test", test_df)
    ]:

        summary.append({
            "Dataset": name,
            "Rows": len(dataset),
            "Churned": int(dataset[TARGET].sum()),
            "Stayed": int((dataset[TARGET] == 0).sum()),
            "Churn Rate (%)": round(
                dataset[TARGET].mean() * 100, 2
            ),
            "Dataset Share (%)": round(
                len(dataset) / len(df) * 100, 2
            )
        })

    print("\nDATASET DISTRIBUTION")
    print("--------------------")

    print(
        pd.DataFrame(summary).to_string(index=False)
    )

    print("\nFEATURE MATRIX SHAPES")
    print("---------------------")

    print("X_train:", X_train.shape)
    print("X_val:", X_val.shape)
    print("X_test:", X_test.shape)

    print("\nTARGET SHAPES")
    print("-------------")

    print("y_train:", y_train.shape)
    print("y_val:", y_val.shape)
    print("y_test:", y_test.shape)

    # Check subscriber overlap
    train_ids = set(train_df[ID_COLUMN])
    val_ids = set(val_df[ID_COLUMN])
    test_ids = set(test_df[ID_COLUMN])

    print("\nSUBSCRIBER OVERLAP CHECK")
    print("------------------------")

    print(
        "Train and validation overlap:",
        len(train_ids & val_ids)
    )

    print(
        "Train and test overlap:",
        len(train_ids & test_ids)
    )

    print(
        "Validation and test overlap:",
        len(val_ids & test_ids)
    )

    # Check leakage columns
    print("\nLEAKAGE CHECK")
    print("-------------")

    for column in LEAKAGE_COLUMNS:
        print(
            f"{column} present in X_train:",
            column in X_train.columns
        )

    print(
        "subscriber_id present in features:",
        ID_COLUMN in X_train.columns
    )

    print(
        "Target present in features:",
        TARGET in X_train.columns
    )

    # Validate exact reference counts
    assert len(train_df) == 1440
    assert len(val_df) == 480
    assert len(test_df) == 480

    assert y_train.sum() == 308
    assert y_val.sum() == 103
    assert y_test.sum() == 103

    assert X_train.shape == (1440, 16)
    assert X_val.shape == (480, 16)
    assert X_test.shape == (480, 16)

    # Validate no overlapping subscribers
    assert not train_ids.intersection(val_ids)
    assert not train_ids.intersection(test_ids)
    assert not val_ids.intersection(test_ids)

    assert len(train_ids | val_ids | test_ids) == 2400

    # Validate permitted features
    for X in [X_train, X_val, X_test]:
        assert not set(LEAKAGE_COLUMNS).intersection(
            X.columns
        )
        assert TARGET not in X.columns
        assert ID_COLUMN not in X.columns

    print("\nALL DATA SPLIT VALIDATION CHECKS PASSED")


if __name__ == "__main__":
    main()
