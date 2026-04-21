"""Train, validation, and test split utilities."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import pandas as pd

if __package__ in {None, ""}:
    sys.path.append(str(Path(__file__).resolve().parents[1]))

from src.config import RAW_DATA_PATH, SPLIT_INFO_PATH, TARGET_COLUMN


MONTH_NAME_TO_NUMBER = {
    "January": 1,
    "February": 2,
    "March": 3,
    "April": 4,
    "May": 5,
    "June": 6,
    "July": 7,
    "August": 8,
    "September": 9,
    "October": 10,
    "November": 11,
    "December": 12,
}


TIME_SPLIT_COLUMNS = [
    "arrival_date_year",
    "arrival_date_month",
    "arrival_date_day_of_month",
]


def build_arrival_date(df: pd.DataFrame) -> pd.Series:
    """Build arrival date from year, month name, and day columns."""
    missing_columns = [column for column in TIME_SPLIT_COLUMNS if column not in df.columns]
    if missing_columns:
        raise ValueError(f"Missing time split columns: {missing_columns}")

    month_number = df["arrival_date_month"].map(MONTH_NAME_TO_NUMBER)
    if month_number.isna().any():
        unknown_months = sorted(df.loc[month_number.isna(), "arrival_date_month"].dropna().unique())
        raise ValueError(f"Unknown arrival_date_month values: {unknown_months}")

    return pd.to_datetime(
        {
            "year": df["arrival_date_year"],
            "month": month_number,
            "day": df["arrival_date_day_of_month"],
        },
        errors="raise",
    )


def _label_summary(df: pd.DataFrame, indices: list[int]) -> dict[str, object]:
    split_df = df.loc[indices]
    counts = split_df[TARGET_COLUMN].value_counts(dropna=False).sort_index()
    total = len(split_df)
    return {
        "rows": total,
        "label_distribution": {
            str(label): {
                "count": int(count),
                "rate": round(float(count / total), 6) if total else 0.0,
            }
            for label, count in counts.items()
        },
    }


def make_time_split(df: pd.DataFrame) -> dict[str, list[int]]:
    """Create deterministic time split using arrival date."""
    arrival_date = build_arrival_date(df)

    train_mask = arrival_date < pd.Timestamp("2017-01-01")
    valid_mask = (arrival_date >= pd.Timestamp("2017-01-01")) & (arrival_date < pd.Timestamp("2017-07-01"))
    test_mask = arrival_date >= pd.Timestamp("2017-07-01")

    split_indices = {
        "train": df.index[train_mask].astype(int).tolist(),
        "valid": df.index[valid_mask].astype(int).tolist(),
        "test": df.index[test_mask].astype(int).tolist(),
    }

    if any(len(indices) == 0 for indices in split_indices.values()):
        raise ValueError(f"Time split produced an empty partition: { {k: len(v) for k, v in split_indices.items()} }")

    return split_indices


def build_split_info(df: pd.DataFrame, split_indices: dict[str, list[int]]) -> dict[str, object]:
    arrival_date = build_arrival_date(df)
    split_info: dict[str, object] = {
        "split_method": "time",
        "target_column": TARGET_COLUMN,
        "duplicate_row_policy": "keep_duplicates_to_preserve_original_distribution",
        "preprocessing_fit_before_split": False,
        "time_column_source": TIME_SPLIT_COLUMNS,
        "rules": {
            "train": "arrival_date < 2017-01-01",
            "valid": "2017-01-01 <= arrival_date < 2017-07-01",
            "test": "arrival_date >= 2017-07-01",
        },
        "total_rows": int(len(df)),
        "partitions": {},
        "indices": split_indices,
    }

    partitions: dict[str, object] = {}
    for name, indices in split_indices.items():
        split_dates = arrival_date.loc[indices]
        partitions[name] = {
            **_label_summary(df, indices),
            "start_date": str(split_dates.min().date()),
            "end_date": str(split_dates.max().date()),
            "index_min": int(min(indices)),
            "index_max": int(max(indices)),
        }

    split_info["partitions"] = partitions
    return split_info


def run_split(input_path: Path = RAW_DATA_PATH, output_path: Path = SPLIT_INFO_PATH) -> Path:
    df = pd.read_csv(input_path)
    split_indices = make_time_split(df)
    split_info = build_split_info(df, split_indices)

    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(split_info, indent=2, ensure_ascii=False), encoding="utf-8")

    print(f"split_method: {split_info['split_method']}")
    for name, info in split_info["partitions"].items():
        print(f"{name}: rows={info['rows']} dates={info['start_date']}..{info['end_date']}")
    print(f"split_info: {output_path}")
    return output_path


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Create train/valid/test split indices.")
    parser.add_argument("--input", type=Path, default=RAW_DATA_PATH, help="Input CSV path.")
    parser.add_argument("--output", type=Path, default=SPLIT_INFO_PATH, help="Output split JSON path.")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    run_split(args.input, args.output)


if __name__ == "__main__":
    main()
