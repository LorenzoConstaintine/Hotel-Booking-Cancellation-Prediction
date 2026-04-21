"""Data audit entrypoint."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import pandas as pd

if __package__ in {None, ""}:
    sys.path.append(str(Path(__file__).resolve().parents[1]))

from src.config import RAW_DATA_PATH, REPORTS_DIR, TARGET_COLUMN


REQUIRED_COLUMNS = [
    "is_canceled",
    "reservation_status",
    "reservation_status_date",
    "children",
    "agent",
    "company",
    "country",
    "arrival_date_year",
    "arrival_date_month",
    "lead_time",
    "adr",
]

HIGH_CARDINALITY_CANDIDATES = ["country", "agent", "company"]


def _format_value(value: object) -> str:
    if pd.isna(value):
        return ""
    if isinstance(value, float):
        return f"{value:.6g}"
    return str(value)


def _markdown_table(rows: list[dict[str, object]], columns: list[str]) -> str:
    if not rows:
        return "_无数据_\n"

    lines = [
        "| " + " | ".join(columns) + " |",
        "| " + " | ".join(["---"] * len(columns)) + " |",
    ]
    for row in rows:
        lines.append("| " + " | ".join(_format_value(row.get(column, "")) for column in columns) + " |")
    return "\n".join(lines) + "\n"


def _dataframe_preview(df: pd.DataFrame, limit: int = 5) -> str:
    rows = df.head(limit).astype(object).where(pd.notna(df.head(limit)), "").to_dict(orient="records")
    return _markdown_table(rows, list(df.columns))


def _dtype_rows(df: pd.DataFrame) -> list[dict[str, object]]:
    return [{"column": column, "dtype": str(dtype)} for column, dtype in df.dtypes.items()]


def _missing_rows(df: pd.DataFrame) -> list[dict[str, object]]:
    missing_count = df.isna().sum()
    missing_rate = missing_count / len(df)
    return [
        {
            "column": column,
            "missing_count": int(missing_count[column]),
            "missing_rate": round(float(missing_rate[column]), 6),
        }
        for column in df.columns
    ]


def _label_distribution(df: pd.DataFrame) -> list[dict[str, object]]:
    if TARGET_COLUMN not in df.columns:
        return []

    counts = df[TARGET_COLUMN].value_counts(dropna=False).sort_index()
    total = len(df)
    return [
        {"label": label, "count": int(count), "rate": round(float(count / total), 6)}
        for label, count in counts.items()
    ]


def _numeric_summary(df: pd.DataFrame) -> list[dict[str, object]]:
    numeric_df = df.select_dtypes(include="number")
    if numeric_df.empty:
        return []

    summary = numeric_df.describe().transpose()
    rows: list[dict[str, object]] = []
    for column, row in summary.iterrows():
        rows.append(
            {
                "column": column,
                "count": row["count"],
                "mean": row["mean"],
                "std": row["std"],
                "min": row["min"],
                "25%": row["25%"],
                "50%": row["50%"],
                "75%": row["75%"],
                "max": row["max"],
            }
        )
    return rows


def _categorical_unique_rows(df: pd.DataFrame) -> list[dict[str, object]]:
    categorical_columns = df.select_dtypes(exclude="number").columns
    rows: list[dict[str, object]] = []
    for column in categorical_columns:
        unique_count = df[column].nunique(dropna=True)
        rows.append(
            {
                "column": column,
                "unique_count": int(unique_count),
                "unique_rate": round(float(unique_count / len(df)), 6),
            }
        )
    return sorted(rows, key=lambda row: row["unique_count"], reverse=True)


def _high_cardinality_rows(df: pd.DataFrame) -> list[dict[str, object]]:
    rows: list[dict[str, object]] = []
    for column in HIGH_CARDINALITY_CANDIDATES:
        if column not in df.columns:
            rows.append(
                {
                    "column": column,
                    "exists": False,
                    "unique_count": "",
                    "unique_rate": "",
                    "high_cardinality": "",
                }
            )
            continue

        unique_count = df[column].nunique(dropna=True)
        unique_rate = unique_count / len(df)
        rows.append(
            {
                "column": column,
                "exists": True,
                "unique_count": int(unique_count),
                "unique_rate": round(float(unique_rate), 6),
                "high_cardinality": bool(unique_count >= 50 or unique_rate >= 0.01),
            }
        )
    return rows


def _anomaly_candidate_rows(df: pd.DataFrame) -> list[dict[str, object]]:
    numeric_df = df.select_dtypes(include="number")
    rows: list[dict[str, object]] = []
    for column in numeric_df.columns:
        series = numeric_df[column].dropna()
        if series.empty:
            continue

        q1 = series.quantile(0.25)
        q3 = series.quantile(0.75)
        iqr = q3 - q1
        lower = q1 - 1.5 * iqr
        upper = q3 + 1.5 * iqr
        outlier_count = int(((series < lower) | (series > upper)).sum()) if iqr > 0 else 0
        outlier_rate = outlier_count / len(series)

        if outlier_rate > 0 or series.min() < 0:
            rows.append(
                {
                    "column": column,
                    "min": series.min(),
                    "max": series.max(),
                    "iqr_lower": lower,
                    "iqr_upper": upper,
                    "outlier_count": outlier_count,
                    "outlier_rate": round(float(outlier_rate), 6),
                }
            )
    return sorted(rows, key=lambda row: row["outlier_rate"], reverse=True)


def build_audit_report(df: pd.DataFrame, input_path: Path) -> str:
    missing_required = [column for column in REQUIRED_COLUMNS if column not in df.columns]
    existing_required = [column for column in REQUIRED_COLUMNS if column in df.columns]
    duplicate_count = int(df.duplicated().sum())

    sections = [
        "# 数据审计报告",
        "",
        "## 基本信息",
        "",
        f"- 数据文件：`{input_path}`",
        f"- 行数：{df.shape[0]}",
        f"- 列数：{df.shape[1]}",
        f"- 重复行数量：{duplicate_count}",
        "",
        "## 关键列检查",
        "",
        f"- 已存在关键列：{', '.join(existing_required) if existing_required else '无'}",
        f"- 缺失关键列：{', '.join(missing_required) if missing_required else '无'}",
        "",
        "## 前 5 行",
        "",
        _dataframe_preview(df),
        "## 每列数据类型",
        "",
        _markdown_table(_dtype_rows(df), ["column", "dtype"]),
        "## 每列缺失率",
        "",
        _markdown_table(_missing_rows(df), ["column", "missing_count", "missing_rate"]),
        "## 标签分布",
        "",
        _markdown_table(_label_distribution(df), ["label", "count", "rate"]),
        "## 数值列描述统计",
        "",
        _markdown_table(
            _numeric_summary(df),
            ["column", "count", "mean", "std", "min", "25%", "50%", "75%", "max"],
        ),
        "## 类别列唯一值个数",
        "",
        _markdown_table(_categorical_unique_rows(df), ["column", "unique_count", "unique_rate"]),
        "## 高基数字段识别",
        "",
        _markdown_table(
            _high_cardinality_rows(df),
            ["column", "exists", "unique_count", "unique_rate", "high_cardinality"],
        ),
        "## 明显异常值候选字段",
        "",
        _markdown_table(
            _anomaly_candidate_rows(df),
            ["column", "min", "max", "iqr_lower", "iqr_upper", "outlier_count", "outlier_rate"],
        ),
    ]
    return "\n".join(sections).rstrip() + "\n"


def run_audit(input_path: Path = RAW_DATA_PATH, output_path: Path | None = None) -> Path:
    if output_path is None:
        output_path = REPORTS_DIR / "data_audit.md"

    df = pd.read_csv(input_path)
    report = build_audit_report(df, input_path)

    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(report, encoding="utf-8")

    print(f"shape: {df.shape}")
    print(f"columns: {list(df.columns)}")
    print(f"dtypes: {df.dtypes.astype(str).to_dict()}")
    print(f"report: {output_path}")
    return output_path


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Generate a data audit report.")
    parser.add_argument("--input", type=Path, default=RAW_DATA_PATH, help="Input CSV path.")
    parser.add_argument(
        "--output",
        type=Path,
        default=REPORTS_DIR / "data_audit.md",
        help="Output markdown report path.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    run_audit(args.input, args.output)


if __name__ == "__main__":
    main()
