"""Error analysis entrypoint."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

if __package__ in {None, ""}:
    sys.path.append(str(Path(__file__).resolve().parents[1]))

from src.config import METRICS_DIR, RAW_DATA_PATH, REPORTS_DIR


GBDT_PREDICTIONS_PATH = METRICS_DIR / "gbdt_predictions.csv"
TUNING_PREDICTIONS_PATH = METRICS_DIR / "tuning_predictions.csv"
THRESHOLD_RECOMMENDATIONS_PATH = METRICS_DIR / "threshold_recommendations.csv"
ERROR_ANALYSIS_PATH = REPORTS_DIR / "error_analysis.md"
ERROR_SLICE_PATH = METRICS_DIR / "error_analysis_slices.csv"
ERROR_EXAMPLES_PATH = METRICS_DIR / "error_analysis_examples.csv"

CANDIDATE_SOURCES = {
    "untuned CatBoost": {
        "prediction_path": GBDT_PREDICTIONS_PATH,
        "model_name": "CatBoostClassifier",
    },
    "tuned LightGBM": {
        "prediction_path": TUNING_PREDICTIONS_PATH,
        "model_name": "LightGBM",
    },
}

PRIMARY_CANDIDATE = "untuned CatBoost"


def _load_thresholds(path: Path = THRESHOLD_RECOMMENDATIONS_PATH) -> dict[str, float]:
    recommendations = pd.read_csv(path)
    max_f1 = recommendations[
        (recommendations["recommendation_type"] == "max_f1") & (recommendations["split"] == "valid")
    ]
    return {
        str(row["candidate_name"]): float(row["threshold"])
        for row in max_f1.to_dict(orient="records")
    }


def _add_analysis_features(df: pd.DataFrame) -> pd.DataFrame:
    result = df.copy()
    children = pd.to_numeric(result.get("children", 0), errors="coerce").fillna(0)
    babies = pd.to_numeric(result.get("babies", 0), errors="coerce").fillna(0)
    result["total_nights"] = (
        pd.to_numeric(result["stays_in_week_nights"], errors="coerce").fillna(0)
        + pd.to_numeric(result["stays_in_weekend_nights"], errors="coerce").fillna(0)
    )
    result["has_children"] = ((children + babies) > 0).astype(int)
    result["lead_time_bin"] = pd.cut(
        pd.to_numeric(result["lead_time"], errors="coerce"),
        bins=[-np.inf, 7, 30, 90, 180, 365, np.inf],
        labels=["0-7", "8-30", "31-90", "91-180", "181-365", "366+"],
    ).astype(str)
    result["total_nights_bin"] = pd.cut(
        result["total_nights"],
        bins=[-np.inf, 1, 3, 7, 14, np.inf],
        labels=["0-1", "2-3", "4-7", "8-14", "15+"],
    ).astype(str)
    if "country" in result.columns:
        top_countries = set(result["country"].value_counts(dropna=False).head(15).index)
        result["country_high_freq"] = result["country"].where(result["country"].isin(top_countries), "Other")
        result["country_high_freq"] = result["country_high_freq"].fillna("Unknown")
    return result


def _load_candidate_predictions(candidate_name: str, threshold: float) -> pd.DataFrame:
    source = CANDIDATE_SOURCES[candidate_name]
    predictions = pd.read_csv(source["prediction_path"])
    predictions = predictions[
        (predictions["model_name"] == source["model_name"]) & (predictions["split"] == "test")
    ].copy()
    predictions["candidate_name"] = candidate_name
    predictions["threshold"] = threshold
    predictions["y_pred_threshold"] = (predictions["y_probability"] >= threshold).astype(int)
    predictions["error_type"] = np.select(
        [
            (predictions["y_true"] == 0) & (predictions["y_pred_threshold"] == 0),
            (predictions["y_true"] == 0) & (predictions["y_pred_threshold"] == 1),
            (predictions["y_true"] == 1) & (predictions["y_pred_threshold"] == 0),
            (predictions["y_true"] == 1) & (predictions["y_pred_threshold"] == 1),
        ],
        ["TN", "FP", "FN", "TP"],
        default="Unknown",
    )
    return predictions


def _prepare_analysis_frame(raw_df: pd.DataFrame, thresholds: dict[str, float]) -> pd.DataFrame:
    raw_features = _add_analysis_features(raw_df)
    frames: list[pd.DataFrame] = []
    for candidate_name, threshold in thresholds.items():
        if candidate_name not in CANDIDATE_SOURCES:
            continue
        predictions = _load_candidate_predictions(candidate_name, threshold)
        merged = predictions.merge(
            raw_features,
            left_on="row_index",
            right_index=True,
            how="left",
            suffixes=("", "_raw"),
        )
        frames.append(merged)
    return pd.concat(frames, ignore_index=True)


def _summarize_overall(analysis_df: pd.DataFrame) -> pd.DataFrame:
    rows: list[dict[str, object]] = []
    for candidate_name, group in analysis_df.groupby("candidate_name"):
        counts = group["error_type"].value_counts()
        total = len(group)
        fp = int(counts.get("FP", 0))
        fn = int(counts.get("FN", 0))
        tp = int(counts.get("TP", 0))
        tn = int(counts.get("TN", 0))
        rows.append(
            {
                "candidate_name": candidate_name,
                "threshold": float(group["threshold"].iloc[0]),
                "rows": total,
                "tn": tn,
                "fp": fp,
                "fn": fn,
                "tp": tp,
                "fp_rate": fp / total,
                "fn_rate": fn / total,
                "precision": tp / (tp + fp) if (tp + fp) else 0.0,
                "recall": tp / (tp + fn) if (tp + fn) else 0.0,
            }
        )
    return pd.DataFrame(rows)


def _slice_summary(analysis_df: pd.DataFrame, dimension: str) -> pd.DataFrame:
    rows: list[dict[str, object]] = []
    for (candidate_name, value), group in analysis_df.groupby(["candidate_name", dimension], dropna=False):
        counts = group["error_type"].value_counts()
        total = len(group)
        fp = int(counts.get("FP", 0))
        fn = int(counts.get("FN", 0))
        tp = int(counts.get("TP", 0))
        tn = int(counts.get("TN", 0))
        rows.append(
            {
                "candidate_name": candidate_name,
                "dimension": dimension,
                "value": "Unknown" if pd.isna(value) else str(value),
                "rows": total,
                "tn": tn,
                "fp": fp,
                "fn": fn,
                "tp": tp,
                "fp_rate": fp / total if total else 0.0,
                "fn_rate": fn / total if total else 0.0,
                "error_rate": (fp + fn) / total if total else 0.0,
                "precision": tp / (tp + fp) if (tp + fp) else 0.0,
                "recall": tp / (tp + fn) if (tp + fn) else 0.0,
            }
        )
    return pd.DataFrame(rows)


def build_slice_tables(analysis_df: pd.DataFrame) -> pd.DataFrame:
    dimensions = [
        column
        for column in [
            "hotel",
            "arrival_date_month",
            "customer_type",
            "market_segment",
            "deposit_type",
            "lead_time_bin",
            "total_nights_bin",
            "country_high_freq",
            "is_repeated_guest",
        ]
        if column in analysis_df.columns
    ]
    return pd.concat([_slice_summary(analysis_df, dimension) for dimension in dimensions], ignore_index=True)


def _top_error_examples(analysis_df: pd.DataFrame) -> pd.DataFrame:
    columns = [
        "candidate_name",
        "error_type",
        "row_index",
        "y_true",
        "y_probability",
        "threshold",
        "hotel",
        "arrival_date_month",
        "customer_type",
        "market_segment",
        "deposit_type",
        "lead_time",
        "total_nights",
        "country",
        "is_repeated_guest",
    ]
    examples = analysis_df[analysis_df["error_type"].isin(["FP", "FN"])].copy()
    examples["error_confidence"] = np.where(
        examples["error_type"] == "FP",
        examples["y_probability"],
        1 - examples["y_probability"],
    )
    examples = examples.sort_values(["candidate_name", "error_type", "error_confidence"], ascending=[True, True, False])
    return examples[[column for column in columns if column in examples.columns]].groupby(
        ["candidate_name", "error_type"], group_keys=False
    ).head(20)


def _markdown_table(df: pd.DataFrame, columns: list[str], max_rows: int = 20) -> str:
    if df.empty:
        return "_无数据_\n"
    display = df.loc[:, columns].head(max_rows).copy()
    lines = [
        "| " + " | ".join(columns) + " |",
        "| " + " | ".join(["---"] * len(columns)) + " |",
    ]
    for row in display.to_dict(orient="records"):
        values = []
        for column in columns:
            value = row[column]
            if isinstance(value, float):
                values.append(f"{value:.6f}")
            else:
                values.append(str(value))
        lines.append("| " + " | ".join(values) + " |")
    return "\n".join(lines) + "\n"


def build_report(overall: pd.DataFrame, slices: pd.DataFrame, examples: pd.DataFrame) -> str:
    primary = overall[overall["candidate_name"] == PRIMARY_CANDIDATE].iloc[0]
    comparison = overall[overall["candidate_name"] != PRIMARY_CANDIDATE].iloc[0]
    lines = [
        "# 误差分析报告",
        "",
        "## 分析设置",
        "",
        f"- 主候选：`{PRIMARY_CANDIDATE}`，阈值 `{primary['threshold']:.2f}`",
        f"- 对照候选：`{comparison['candidate_name']}`，阈值 `{comparison['threshold']:.2f}`",
        "- 数据范围：测试集",
        "- 数据来源：阶段 11 的现有预测概率，不重新训练模型",
        "",
        "## 整体 FP/FN 概览",
        "",
        _markdown_table(
            overall.sort_values("candidate_name"),
            ["candidate_name", "threshold", "rows", "tn", "fp", "fn", "tp", "fp_rate", "fn_rate", "precision", "recall"],
        ),
        "## 主候选切片误差 Top 维度",
        "",
    ]

    primary_slices = slices[slices["candidate_name"] == PRIMARY_CANDIDATE]
    for dimension in primary_slices["dimension"].drop_duplicates():
        dimension_df = primary_slices[primary_slices["dimension"] == dimension].sort_values(
            ["error_rate", "rows"], ascending=[False, False]
        )
        lines.extend(
            [
                f"### {dimension}",
                "",
                _markdown_table(
                    dimension_df,
                    ["value", "rows", "fp", "fn", "tp", "tn", "error_rate", "fp_rate", "fn_rate", "precision", "recall"],
                    max_rows=10,
                ),
            ]
        )

    lines.extend(
        [
            "## 高置信错误样本",
            "",
            "以下样本用于定位错误模式，按错误置信度排序，每个候选和错误类型最多保留 20 条。",
            "",
        ]
    )
    example_columns = [
        column
        for column in [
            "row_index",
            "y_true",
            "y_probability",
            "threshold",
            "hotel",
            "arrival_date_month",
            "customer_type",
            "market_segment",
            "deposit_type",
            "lead_time",
            "total_nights",
            "country",
            "is_repeated_guest",
        ]
        if column in examples.columns
    ]
    for candidate_name in [PRIMARY_CANDIDATE, comparison["candidate_name"]]:
        for error_type in ["FP", "FN"]:
            subset = examples[
                (examples["candidate_name"] == candidate_name) & (examples["error_type"] == error_type)
            ]
            lines.extend(
                [
                    f"### {candidate_name} {error_type}",
                    "",
                    _markdown_table(subset, example_columns, max_rows=10),
                ]
            )

    lines.extend(["## 结论", ""])

    if primary["fp"] < comparison["fp"] and primary["fn"] > comparison["fn"]:
        lines.append(
            f"- `{PRIMARY_CANDIDATE}` 相比 `{comparison['candidate_name']}` FP 更少、FN 更多，整体更偏保守。"
        )
    elif primary["fn"] < comparison["fn"] and primary["fp"] > comparison["fp"]:
        lines.append(
            f"- `{PRIMARY_CANDIDATE}` 相比 `{comparison['candidate_name']}` FN 更少、FP 更多，整体更偏召回。"
        )
    else:
        lines.append(
            f"- `{PRIMARY_CANDIDATE}` 与 `{comparison['candidate_name']}` 的 FP/FN 结构接近，需要结合业务成本继续判断。"
        )
    lines.append(
        f"- 当前仍建议以 `{PRIMARY_CANDIDATE}` 作为最终模型主候选，因为其测试集 F1 和准确率略优于对照模型。"
    )
    lines.append("- 下一阶段模型解释应重点查看导致 FP/FN 的高风险特征，例如押金类型、提前期、市场渠道、客户类型和国家地区。")
    return "\n".join(lines) + "\n"


def run_error_analysis(
    report_path: Path = ERROR_ANALYSIS_PATH,
    slice_path: Path = ERROR_SLICE_PATH,
    examples_path: Path = ERROR_EXAMPLES_PATH,
) -> tuple[Path, Path, Path]:
    thresholds = _load_thresholds()
    raw_df = pd.read_csv(RAW_DATA_PATH)
    analysis_df = _prepare_analysis_frame(raw_df, thresholds)
    overall = _summarize_overall(analysis_df)
    slices = build_slice_tables(analysis_df)
    examples = _top_error_examples(analysis_df)

    report_path.parent.mkdir(parents=True, exist_ok=True)
    slice_path.parent.mkdir(parents=True, exist_ok=True)
    examples_path.parent.mkdir(parents=True, exist_ok=True)

    slices.to_csv(slice_path, index=False)
    examples.to_csv(examples_path, index=False)
    report_path.write_text(build_report(overall, slices, examples), encoding="utf-8")

    print(f"report: {report_path}")
    print(f"slices: {slice_path}")
    print(f"examples: {examples_path}")
    return report_path, slice_path, examples_path


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Analyze FP/FN errors for selected model candidates.")
    parser.add_argument("--report", type=Path, default=ERROR_ANALYSIS_PATH, help="Output markdown report.")
    parser.add_argument("--slices", type=Path, default=ERROR_SLICE_PATH, help="Output slice metrics CSV.")
    parser.add_argument("--examples", type=Path, default=ERROR_EXAMPLES_PATH, help="Output high-confidence examples CSV.")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    run_error_analysis(args.report, args.slices, args.examples)


if __name__ == "__main__":
    main()
