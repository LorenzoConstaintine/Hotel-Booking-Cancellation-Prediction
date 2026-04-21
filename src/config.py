"""Project configuration constants."""

from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = PROJECT_ROOT / "data"
RAW_DATA_DIR = DATA_DIR / "raw"
INTERIM_DATA_DIR = DATA_DIR / "interim"
PROCESSED_DATA_DIR = DATA_DIR / "processed"
OUTPUTS_DIR = PROJECT_ROOT / "outputs"
REPORTS_DIR = OUTPUTS_DIR / "reports"
METRICS_DIR = OUTPUTS_DIR / "metrics"
FIGURES_DIR = OUTPUTS_DIR / "figures"
MODELS_DIR = OUTPUTS_DIR / "models"
FINAL_DIR = OUTPUTS_DIR / "final"
LOGS_DIR = PROJECT_ROOT / "logs"

RAW_DATA_PATH = RAW_DATA_DIR / "hotel_bookings.csv"
SPLIT_INFO_PATH = METRICS_DIR / "split_info.json"
PREPROCESSOR_PATH = MODELS_DIR / "preprocessor.joblib"
FEATURE_INFO_PATH = METRICS_DIR / "feature_info.json"
TARGET_COLUMN = "is_canceled"
LEAKAGE_COLUMNS = ["reservation_status", "reservation_status_date"]
CAUTION_COLUMNS = ["assigned_room_type", "booking_changes"]
FEATURE_MODES = {
    "strict_features": {
        "drop_columns": LEAKAGE_COLUMNS + CAUTION_COLUMNS,
        "description": "Only booking-time or earlier information is retained.",
    },
    "extended_features": {
        "drop_columns": LEAKAGE_COLUMNS,
        "description": "Later pre-arrival information may be retained for comparison.",
    },
}
RANDOM_STATE = 42
