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
LOGS_DIR = PROJECT_ROOT / "logs"

RAW_DATA_PATH = RAW_DATA_DIR / "hotel_bookings.csv"
TARGET_COLUMN = "is_canceled"
LEAKAGE_COLUMNS = ["reservation_status", "reservation_status_date"]
RANDOM_STATE = 42

