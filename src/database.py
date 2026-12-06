
from pathlib import Path
import sqlite3
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]

CLEAN_DIR = ROOT / "data" / "clean"
DB_PATH = ROOT / "data" / "tataplay.db"


def create_database():
    DB_PATH.parent.mkdir(parents=True, exist_ok=True)

    # Load cleaned datasets
    subscribers = pd.read_csv(CLEAN_DIR / "subscribers.csv")
    recharges = pd.read_csv(CLEAN_DIR / "recharges.csv")
    plans = pd.read_csv(CLEAN_DIR / "plans.csv")

    # Connect to SQLite database
    connection = sqlite3.connect(DB_PATH)

    try:
        # Store datasets as SQLite tables
        subscribers.to_sql(
            "subscribers", connection, if_exists="replace", index=False
        )

        recharges.to_sql(
            "recharges", connection, if_exists="replace", index=False
        )

        plans.to_sql(
            "plans", connection, if_exists="replace", index=False
        )

        connection.commit()

        print("DATABASE CREATED SUCCESSFULLY")
        print("------------------------------")
        print("Database:", DB_PATH)

        # Verify tables and row counts
        cursor = connection.cursor()

        cursor.execute(
            "SELECT name FROM sqlite_master WHERE type='table' ORDER BY name"
        )

        tables = cursor.fetchall()

        print("\nTables:")
        for (table_name,) in tables:
            cursor.execute(f"SELECT COUNT(*) FROM {table_name}")
            count = cursor.fetchone()[0]
            print(f"{table_name}: {count} rows")

    finally:
        connection.close()


if __name__ == "__main__":
    create_database()
