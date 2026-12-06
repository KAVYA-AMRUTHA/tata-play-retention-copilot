
from pathlib import Path
import sqlite3
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]

DB_PATH = ROOT / "data" / "tataplay.db"
SQL_PATH = ROOT / "sql" / "queries.sql"
CLEAN_DIR = ROOT / "data" / "clean"


def main():
    sql_text = SQL_PATH.read_text(encoding="utf-8")

    queries = [
        query.strip()
        for query in sql_text.split(";")
        if query.strip()
    ]

    connection = sqlite3.connect(DB_PATH)

    try:
        for index, query in enumerate(queries, start=1):

            print("\n" + "=" * 70)
            print(f"QUERY {index} RESULTS")
            print("=" * 70)

            result = pd.read_sql_query(query, connection)

            if index == 2:
                print(result.head(10).to_string(index=False))

                print("\nZero-tenure subscribers:",
                      (result["tenure_months"] == 0).sum())

            elif index == 3:
                print("Subscribers with RANK = 1:")

                top_counts = result[
                    result["spending_rank"] == 1
                ].groupby("city").size()

                print(top_counts.to_string())

                print("\nSubscribers with ROW_NUMBER = 1:")

                print(
                    result[result["row_num"] == 1]
                    .groupby("city").size().to_string()
                )

                print("\nKolkata - first four rows:")

                print(
                    result[result["city"] == "Kolkata"]
                    .head(4).to_string(index=False)
                )

            else:
                print(result.to_string(index=False))

            print("\nRows returned:", len(result))

    finally:
        connection.close()

    # Pandas verification of Query 1
    subscribers = pd.read_csv(CLEAN_DIR / "subscribers.csv")
    recharges = pd.read_csv(CLEAN_DIR / "recharges.csv")
    plans = pd.read_csv(CLEAN_DIR / "plans.csv")

    successful = recharges[recharges["status"] == "success"]

    merged = successful.merge(
        subscribers[["subscriber_id", "plan_id"]],
        on="subscriber_id"
    ).merge(
        plans[["plan_id", "plan_name"]],
        on="plan_id"
    )

    verification = merged.groupby("plan_name").agg(
        total_revenue=("amount_inr", "sum"),
        average_recharge=("amount_inr", "mean"),
        subscriber_count=("subscriber_id", "nunique")
    ).round(2)

    print("\nPANDAS VERIFICATION - PREMIUM PLAN")
    print(verification.loc[["Premium"]].to_string())


if __name__ == "__main__":
    main()
