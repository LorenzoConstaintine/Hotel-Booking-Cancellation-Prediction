"""Feature engineering utilities."""

from __future__ import annotations

import argparse
import json
import sys
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import pandas as pd

if __package__ in {None, ""}:
    sys.path.append(str(Path(__file__).resolve().parents[1]))

from src.config import FEATURE_INFO_PATH, RAW_DATA_PATH, REPORTS_DIR
from src.split import MONTH_NAME_TO_NUMBER


FEATURE_VERSION = "features_v1"
DEFAULT_PEAK_SEASON_MONTHS = [7, 8]
LOG1P_COLUMNS = [
    "lead_time",
    "adr",
    "days_in_waiting_list",
    "previous_cancellations",
    "previous_bookings_not_canceled",
]


@dataclass
class FeatureEngineeringConfig:
    version: str = FEATURE_VERSION
    add_basic_features: bool = True
    add_time_features: bool = True
    add_log1p_features: bool = True
    peak_season_months: list[int] = field(default_factory=lambda: DEFAULT_PEAK_SEASON_MONTHS.copy())


def _safe_numeric(df: pd.DataFrame, column: str, default: float = 0.0) -> pd.Series:
    if column not in df.columns:
        return pd.Series(default, index=df.index)
    return pd.to_numeric(df[column], errors="coerce").fillna(default)


def _arrival_month_number(df: pd.DataFrame) -> pd.Series:
    if "arrival_date_month" not in df.columns:
        return pd.Series(np.nan, index=df.index)
    if pd.api.types.is_numeric_dtype(df["arrival_date_month"]):
        return pd.to_numeric(df["arrival_date_month"], errors="coerce")
    return df["arrival_date_month"].map(MONTH_NAME_TO_NUMBER)


def _season_from_month(month: float) -> str:
    if pd.isna(month):
        return "Unknown"
    month_int = int(month)
    if month_int in {12, 1, 2}:
        return "winter"
    if month_int in {3, 4, 5}:
        return "spring"
    if month_int in {6, 7, 8}:
        return "summer"
    return "autumn"


def apply_feature_engineering(
    df: pd.DataFrame,
    config: FeatureEngineeringConfig | None = None,
) -> pd.DataFrame:
    """Create deterministic, non-leaking features from raw columns."""
    if config is None:
        config = FeatureEngineeringConfig()

    result = df.copy()
    created_columns: list[str] = []

    if config.add_basic_features:
        adults = _safe_numeric(result, "adults")
        children = _safe_numeric(result, "children")
        babies = _safe_numeric(result, "babies")
        weekend_nights = _safe_numeric(result, "stays_in_weekend_nights")
        week_nights = _safe_numeric(result, "stays_in_week_nights")
        special_requests = _safe_numeric(result, "total_of_special_requests")
        parking_spaces = _safe_numeric(result, "required_car_parking_spaces")
        previous_cancellations = _safe_numeric(result, "previous_cancellations")
        previous_not_canceled = _safe_numeric(result, "previous_bookings_not_canceled")

        result["total_guests"] = adults + children + babies
        result["total_nights"] = weekend_nights + week_nights
        result["has_children"] = ((children + babies) > 0).astype(int)
        result["has_special_request"] = (special_requests > 0).astype(int)
        result["need_parking"] = (parking_spaces > 0).astype(int)
        result["is_family"] = ((children + babies) > 0).astype(int)
        result["total_previous_history"] = previous_cancellations + previous_not_canceled
        created_columns.extend(
            [
                "total_guests",
                "total_nights",
                "has_children",
                "has_special_request",
                "need_parking",
                "is_family",
                "total_previous_history",
            ]
        )

    if config.add_time_features:
        month_number = _arrival_month_number(result)
        if not month_number.isna().all():
            result["arrival_month_number"] = month_number
            result["arrival_quarter"] = ((month_number - 1) // 3 + 1).astype("Int64")
            result["arrival_season"] = month_number.map(_season_from_month)
            result["is_peak_season"] = month_number.isin(config.peak_season_months).astype(int)
            created_columns.extend(
                [
                    "arrival_month_number",
                    "arrival_quarter",
                    "arrival_season",
                    "is_peak_season",
                ]
            )

    if config.add_log1p_features:
        for column in LOG1P_COLUMNS:
            if column not in result.columns:
                continue
            numeric = pd.to_numeric(result[column], errors="coerce")
            clipped = numeric.clip(lower=0)
            feature_name = f"{column}_log1p"
            result[feature_name] = np.log1p(clipped)
            created_columns.append(feature_name)

    result.attrs["feature_version"] = config.version
    result.attrs["created_feature_columns"] = created_columns
    return result


def build_feature_report(
    original_columns: list[str],
    engineered_df: pd.DataFrame,
    config: FeatureEngineeringConfig,
) -> str:
    created_columns = engineered_df.attrs.get("created_feature_columns", [])
    lines = [
        "# 特征工程报告",
        "",
        f"- 特征版本：`{config.version}`",
        f"- 原始列数：{len(original_columns)}",
        f"- 特征工程后列数：{engineered_df.shape[1]}",
        f"- 新增特征数：{len(created_columns)}",
        f"- 旺季月份配置：{', '.join(str(month) for month in config.peak_season_months)}",
        "",
        "## 新增特征",
        "",
        "| feature | description |",
        "| --- | --- |",
    ]
    descriptions = {
        "total_guests": "adults + children + babies",
        "total_nights": "stays_in_week_nights + stays_in_weekend_nights",
        "has_children": "children + babies > 0",
        "has_special_request": "total_of_special_requests > 0",
        "need_parking": "required_car_parking_spaces > 0",
        "is_family": "children + babies > 0",
        "total_previous_history": "previous_cancellations + previous_bookings_not_canceled",
        "arrival_month_number": "arrival_date_month mapped to month number",
        "arrival_quarter": "quarter derived from arrival month",
        "arrival_season": "season derived from arrival month",
        "is_peak_season": "arrival month in configured peak season months",
    }
    for column in created_columns:
        description = descriptions.get(column, "log1p transform clipped at zero before log")
        lines.append(f"| {column} | {description} |")
    return "\n".join(lines) + "\n"


def write_feature_metadata(
    engineered_df: pd.DataFrame,
    config: FeatureEngineeringConfig,
    output_path: Path = FEATURE_INFO_PATH,
) -> Path:
    metadata = {
        "feature_version": config.version,
        "config": {
            "add_basic_features": config.add_basic_features,
            "add_time_features": config.add_time_features,
            "add_log1p_features": config.add_log1p_features,
            "peak_season_months": config.peak_season_months,
        },
        "created_feature_columns": engineered_df.attrs.get("created_feature_columns", []),
        "total_columns_after_engineering": int(engineered_df.shape[1]),
    }
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(metadata, indent=2, ensure_ascii=False), encoding="utf-8")
    return output_path


def run_feature_engineering(
    input_path: Path = RAW_DATA_PATH,
    report_path: Path = REPORTS_DIR / "feature_engineering.md",
    metadata_path: Path = FEATURE_INFO_PATH,
    config: FeatureEngineeringConfig | None = None,
) -> tuple[Path, Path]:
    if config is None:
        config = FeatureEngineeringConfig()
    df = pd.read_csv(input_path)
    engineered_df = apply_feature_engineering(df, config)

    report_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.write_text(build_feature_report(list(df.columns), engineered_df, config), encoding="utf-8")
    write_feature_metadata(engineered_df, config, metadata_path)

    print(f"feature_version: {config.version}")
    print(f"created_features: {len(engineered_df.attrs.get('created_feature_columns', []))}")
    print(f"report: {report_path}")
    print(f"metadata: {metadata_path}")
    return report_path, metadata_path


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Generate feature engineering report and metadata.")
    parser.add_argument("--input", type=Path, default=RAW_DATA_PATH, help="Input CSV path.")
    parser.add_argument(
        "--report",
        type=Path,
        default=REPORTS_DIR / "feature_engineering.md",
        help="Output feature engineering report path.",
    )
    parser.add_argument(
        "--metadata",
        type=Path,
        default=FEATURE_INFO_PATH,
        help="Output feature metadata path.",
    )
    parser.add_argument("--disable-log1p", action="store_true", help="Disable log1p feature variants.")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    config = FeatureEngineeringConfig(add_log1p_features=not args.disable_log1p)
    run_feature_engineering(args.input, args.report, args.metadata, config)


if __name__ == "__main__":
    main()
