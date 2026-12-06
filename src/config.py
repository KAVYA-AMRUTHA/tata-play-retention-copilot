
from pathlib import Path

# Project paths
ROOT = Path(__file__).resolve().parents[1]

DATA_DIR = ROOT / "data"
RAW_DIR = DATA_DIR / "raw"
CLEAN_DIR = DATA_DIR / "clean"
OUTPUT_DIR = ROOT / "outputs"

DB_PATH = DATA_DIR / "tataplay.db"

# ML configuration
RANDOM_STATE = 42
AS_OF_DATE = "2026-03-31"
WINDOW_START = "2025-10-01"

TARGET = "churned"
ID_COLUMN = "subscriber_id"

# Numerical features
NUMERIC_FEATURES = [
    "tenure_months",
    "age",
    "add_on_count",
    "monthly_recharge_inr",
    "hours_watched_per_week",
    "hd_hours_per_week",
    "sports_hours_per_week",
    "channels_watched",
    "support_calls_90d",
    "n_success_6m",
    "n_failed_6m",
    "recency_days"
]

# Categorical features
CATEGORICAL_FEATURES = [
    "city",
    "plan_id",
    "payment_mode",
    "auto_renew"
]

FEATURE_COLUMNS = NUMERIC_FEATURES + CATEGORICAL_FEATURES

# Leakage columns
LEAKAGE_COLUMNS = [
    "closure_request_logged",
    "next_cycle_recharge_inr"
]

# Business costs in INR
FALSE_NEGATIVE_COST = 1200
FALSE_POSITIVE_COST = 300

# Dataset splitting
TEST_SIZE = 0.20
VALIDATION_SIZE = 0.25
