
from pathlib import Path
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]

RAW_DIR = ROOT / "data" / "raw"
CLEAN_DIR = ROOT / "data" / "clean"


def clean_subscribers():
    CLEAN_DIR.mkdir(parents=True, exist_ok=True)

    # Load raw subscribers
    df = pd.read_csv(RAW_DIR / "subscribers.csv")

    print("Original rows:", len(df))

    # Remove exact duplicate rows
    df = df.drop_duplicates()
    print("Rows after removing duplicates:", len(df))

    # Normalize city names
    city_mapping = {
        "bangalore": "Bengaluru",
        "bombay": "Mumbai",
        "madras": "Chennai",
        "calcutta": "Kolkata",
        "new delhi": "Delhi",
        "hyd": "Hyderabad"
    }

    df["city"] = df["city"].str.strip()

    df["city"] = df["city"].apply(
        lambda city: city_mapping.get(city.lower(), city.title())
    )

    # Normalize auto-renew values
    auto_renew_mapping = {
        "yes": "Yes",
        "y": "Yes",
        "no": "No",
        "n": "No"
    }

    df["auto_renew"] = df["auto_renew"].str.strip().str.lower()
    df["auto_renew"] = df["auto_renew"].map(auto_renew_mapping)

    # Convert invalid ages to missing values
    df["age"] = pd.to_numeric(df["age"], errors="coerce")
    invalid_age = ~df["age"].between(10, 100)
    df.loc[invalid_age, "age"] = pd.NA

    # Save cleaned subscribers
    output_path = CLEAN_DIR / "subscribers.csv"
    df.to_csv(output_path, index=False)

    # Display cleaning summary
    print("\nSUBSCRIBER CLEANING SUMMARY")
    print("---------------------------")
    print("Final rows:", len(df))
    print("Missing ages:", df["age"].isna().sum())
    print("Missing payment modes:", df["payment_mode"].isna().sum())
    print("Missing next-cycle recharge:", df["next_cycle_recharge_inr"].isna().sum())

    print("\nCity counts:")
    print(df["city"].value_counts().to_string())

    print("\nAuto-renew counts:")
    print(df["auto_renew"].value_counts().to_string())

    print("\nChurn counts:")
    print(df["churned"].value_counts().to_string())

    print("\nChurn rate:", round(df["churned"].mean() * 100, 2), "%")

    print("\nSaved:", output_path)


def clean_recharges():
    # Load raw datasets
    recharges = pd.read_csv(RAW_DIR / "recharges.csv")
    subscribers = pd.read_csv(CLEAN_DIR / "subscribers.csv")

    print("\nOriginal recharge rows:", len(recharges))

    # Remove exact duplicate rows
    recharges = recharges.drop_duplicates()
    print("After removing duplicates:", len(recharges))

    # Remove recharge rows with unknown subscriber IDs
    valid_subscriber_ids = set(subscribers["subscriber_id"])

    recharges = recharges[
        recharges["subscriber_id"].isin(valid_subscriber_ids)
    ].copy()

    print("After removing unmatched subscribers:", len(recharges))

    # Normalize status values
    recharges["status"] = (
        recharges["status"].astype(str).str.strip().str.lower()
    )

    # Convert recharge amounts to numeric
    recharges["amount_inr"] = pd.to_numeric(
        recharges["amount_inr"], errors="coerce"
    )

    # Rebuild missing or invalid amounts using monthly recharge
    monthly_recharge = subscribers.set_index(
        "subscriber_id"
    )["monthly_recharge_inr"]

    invalid_amounts = recharges["amount_inr"].isna()
    print("Rebuilt recharge amounts:", invalid_amounts.sum())
    recharges.loc[invalid_amounts, "amount_inr"] = (
        recharges.loc[invalid_amounts, "subscriber_id"]
        .map(monthly_recharge)
    )

    # Parse recharge dates
    recharges["recharge_date"] = pd.to_datetime(
        recharges["recharge_date"], errors="coerce"
    )

    # Save cleaned recharges
    output_path = CLEAN_DIR / "recharges.csv"
    recharges.to_csv(output_path, index=False)

    # Display summary
    print("\nRECHARGE CLEANING SUMMARY")
    print("-------------------------")
    print("Final recharge rows:", len(recharges))
    print("Missing amounts:", recharges["amount_inr"].isna().sum())
    print("Missing dates:", recharges["recharge_date"].isna().sum())

    print("\nStatus counts:")
    print(recharges["status"].value_counts().to_string())

    successful_total = recharges.loc[
        recharges["status"] == "success", "amount_inr"
    ].sum()

    print("\nSuccessful recharge total:", successful_total)
    print("\nSaved:", output_path)


def clean_plans():
    # Load raw plans
    plans = pd.read_csv(RAW_DIR / "plans.csv")

    print("\nPLANS DATASET")
    print("-------------")
    print("Original rows:", len(plans))
    print("Columns:", list(plans.columns))

    # Copy plans unchanged
    output_path = CLEAN_DIR / "plans.csv"
    plans.to_csv(output_path, index=False)

    print("Final rows:", len(plans))
    print("Saved:", output_path)


if __name__ == "__main__":
    clean_subscribers()
    clean_recharges()
    clean_plans()