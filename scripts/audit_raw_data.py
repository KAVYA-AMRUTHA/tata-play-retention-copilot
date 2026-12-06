
from pathlib import Path
import pandas as pd

# Project directory
ROOT = Path(__file__).resolve().parents[1]
RAW_DIR = ROOT / "data" / "raw"


def audit_table(df, table_name):
    """Print shape, data types, and missing-value counts and percentages."""
    print(f"\n{'=' * 70}")
    print(f"RAW DATA AUDIT: {table_name}")
    print(f"{'=' * 70}")

    print("\n1. SHAPE")
    print(f"Rows: {df.shape[0]}")
    print(f"Columns: {df.shape[1]}")

    print("\n2. DATA TYPES")
    print(df.dtypes.to_string())

    print("\n3. MISSING VALUES")
    report = pd.DataFrame({
        "data_type": df.dtypes.astype(str),
        "missing_count": df.isna().sum(),
        "missing_percentage": (df.isna().mean() * 100).round(2)
    })
    print(report.to_string())


def main():
    """Load both raw datasets and calculate all required audit checks."""
    subscribers = pd.read_csv(RAW_DIR / "subscribers.csv")
    recharges = pd.read_csv(RAW_DIR / "recharges.csv")

    audit_table(subscribers, "subscribers.csv")
    audit_table(recharges, "recharges.csv")

    print("\n" + "=" * 70)
    print("4. SUBSCRIBER DATA-QUALITY CHECKS")
    print("=" * 70)

    print("Exact duplicate rows:", subscribers.duplicated().sum())
    print("Distinct subscriber IDs:", subscribers["subscriber_id"].nunique())
    print("Blank age:", subscribers["age"].isna().sum())

    invalid_age = (
        subscribers["age"].notna()
        & ~subscribers["age"].between(10, 100)
    )
    print("Invalid ages outside 10-100:", invalid_age.sum())

    print("Blank payment modes:", subscribers["payment_mode"].isna().sum())
    print("Distinct raw city spellings:", subscribers["city"].nunique())
    print("Distinct raw auto-renew spellings:", subscribers["auto_renew"].nunique())
    print(
        "Blank next-cycle recharge:",
        subscribers["next_cycle_recharge_inr"].isna().sum()
    )

    print("\n" + "=" * 70)
    print("5. RECHARGE DATA-QUALITY CHECKS")
    print("=" * 70)

    numeric_amount = pd.to_numeric(
        recharges["amount_inr"], errors="coerce"
    )

    non_numeric_amount = (
        recharges["amount_inr"].notna()
        & numeric_amount.isna()
    )

    valid_subscriber_ids = set(subscribers["subscriber_id"])
    unmatched = ~recharges["subscriber_id"].isin(valid_subscriber_ids)

    print("Exact duplicate rows:", recharges.duplicated().sum())
    print("Distinct recharge IDs:", recharges["recharge_id"].nunique())
    print("Non-numeric recharge amounts:", non_numeric_amount.sum())
    print("Distinct raw status spellings:", recharges["status"].nunique())
    print("Rows without a matching subscriber:", unmatched.sum())


if __name__ == "__main__":
    main()
