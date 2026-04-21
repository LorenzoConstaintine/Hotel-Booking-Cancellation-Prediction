"""Leakage-control utilities."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import pandas as pd

if __package__ in {None, ""}:
    sys.path.append(str(Path(__file__).resolve().parents[1]))

from src.config import (
    FEATURE_MODES,
    LEAKAGE_COLUMNS,
    METRICS_DIR,
    RAW_DATA_PATH,
    REPORTS_DIR,
    TARGET_COLUMN,
)


POST_OUTCOME_KEYWORDS = [
    "status",
    "outcome",
    "result",
    "refund",
    "settlement",
    "checkout",
    "check_out",
    "cancel_reason",
]


def detect_suspected_leakage_columns(
    candidate_columns: list[str],
    target_column: str = TARGET_COLUMN,
    known_leakage_columns: list[str] | None = None,
) -> list[str]:
    """Return candidate columns that look like leakage or target columns."""
    if known_leakage_columns is None:
        known_leakage_columns = LEAKAGE_COLUMNS

    suspected: list[str] = []
    known = set(known_leakage_columns)
    for column in candidate_columns:
        normalized = column.lower()
        if column == target_column:
            suspected.append(column)
            continue
        if column in known:
            suspected.append(column)
            continue
        if any(keyword in normalized for keyword in POST_OUTCOME_KEYWORDS):
            suspected.append(column)

    return list(dict.fromkeys(suspected))


def get_feature_columns(
    columns: list[str],
    feature_mode: str,
    target_column: str = TARGET_COLUMN,
) -> list[str]:
    """Return model feature columns after applying leakage-control rules."""
    if feature_mode not in FEATURE_MODES:
        allowed_modes = ", ".join(sorted(FEATURE_MODES))
        raise ValueError(f"Unknown feature_mode={feature_mode!r}. Allowed: {allowed_modes}")

    drop_columns = set(FEATURE_MODES[feature_mode]["drop_columns"])
    drop_columns.add(target_column)
    suspected = set(detect_suspected_leakage_columns(columns, target_column=target_column))
    drop_columns.update(suspected)

    return [column for column in columns if column not in drop_columns]


def build_leakage_report(df: pd.DataFrame) -> str:
    candidate_columns = list(df.columns)
    suspected = detect_suspected_leakage_columns(candidate_columns)
    lines = [
        "# 泄漏控制报告",
        "",
        "## 固定策略",
        "",
        f"- 标签列：`{TARGET_COLUMN}`",
        "- 必删泄漏列：`reservation_status`、`reservation_status_date`",
        "- 谨慎列：`assigned_room_type`、`booking_changes`",
        "- 重复行处理：保留重复行，保持原始数据分布",
        "",
        "## 疑似泄漏列检查",
        "",
        "| column | reason |",
        "| --- | --- |",
    ]

    for column in suspected:
        if column == TARGET_COLUMN:
            reason = "target column"
        elif column in LEAKAGE_COLUMNS:
            reason = "known leakage column"
        else:
            reason = "post-outcome keyword"
        lines.append(f"| {column} | {reason} |")

    lines.extend(["", "## 特征模式", ""])
    for mode, config in FEATURE_MODES.items():
        feature_columns = get_feature_columns(candidate_columns, mode)
        dropped_columns = [column for column in candidate_columns if column not in feature_columns]
        lines.extend(
            [
                f"### {mode}",
                "",
                f"- 说明：{config['description']}",
                f"- 特征数量：{len(feature_columns)}",
                f"- 删除列：{', '.join(f'`{column}`' for column in dropped_columns)}",
                "",
            ]
        )

    return "\n".join(lines).rstrip() + "\n"


def write_feature_mode_metadata(df: pd.DataFrame, output_path: Path) -> None:
    metadata = {}
    for mode in FEATURE_MODES:
        feature_columns = get_feature_columns(list(df.columns), mode)
        metadata[mode] = {
            "feature_count": len(feature_columns),
            "feature_columns": feature_columns,
            "dropped_columns": [column for column in df.columns if column not in feature_columns],
        }

    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(metadata, indent=2, ensure_ascii=False), encoding="utf-8")


def run_leakage_control(
    input_path: Path = RAW_DATA_PATH,
    report_path: Path = REPORTS_DIR / "leakage_control.md",
    metadata_path: Path = METRICS_DIR / "feature_modes.json",
) -> tuple[Path, Path]:
    df = pd.read_csv(input_path)
    report_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.write_text(build_leakage_report(df), encoding="utf-8")
    write_feature_mode_metadata(df, metadata_path)

    print(f"report: {report_path}")
    print(f"metadata: {metadata_path}")
    return report_path, metadata_path


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Generate leakage-control artifacts.")
    parser.add_argument("--input", type=Path, default=RAW_DATA_PATH, help="Input CSV path.")
    parser.add_argument(
        "--report",
        type=Path,
        default=REPORTS_DIR / "leakage_control.md",
        help="Output markdown report path.",
    )
    parser.add_argument(
        "--metadata",
        type=Path,
        default=METRICS_DIR / "feature_modes.json",
        help="Output feature mode metadata path.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    run_leakage_control(args.input, args.report, args.metadata)


if __name__ == "__main__":
    main()
