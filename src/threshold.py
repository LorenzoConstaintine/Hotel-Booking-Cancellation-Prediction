"""Threshold optimization entrypoint."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score, precision_score, recall_score

if __package__ in {None, ""}:
    sys.path.append(str(Path(__file__).resolve().parents[1]))

from src.config import FIGURES_DIR, METRICS_DIR, REPORTS_DIR


GBDT_PREDICTIONS_PATH = METRICS_DIR / "gbdt_predictions.csv"
TUNING_PREDICTIONS_PATH = METRICS_DIR / "tuning_predictions.csv"
THRESHOLD_RESULTS_PATH = METRICS_DIR / "threshold_results.csv"
THRESHOLD_RECOMMENDATIONS_PATH = METRICS_DIR / "threshold_recommendations.csv"
THRESHOLD_REPORT_PATH = REPORTS_DIR / "threshold_report.md"
THRESHOLD_CURVE_PATH = FIGURES_DIR / "threshold_curve.png"

CANDIDATES = [
    {
        "candidate_name": "untuned CatBoost",
        "source_path": GBDT_PREDICTIONS_PATH,
        "model_name": "CatBoostClassifier",
    },
    {
        "candidate_name": "tuned LightGBM",
        "source_path": TUNING_PREDICTIONS_PATH,
        "model_name": "LightGBM",
    },
]


def _thresholds() -> np.ndarray:
    return np.round(np.arange(0.05, 0.951, 0.01), 2)


def _metrics_at_threshold(y_true: pd.Series, y_probability: pd.Series, threshold: float) -> dict[str, object]:
    y_pred = (y_probability >= threshold).astype(int)
    cm = confusion_matrix(y_true, y_pred, labels=[0, 1])
    return {
        "threshold": float(threshold),
        "precision": float(precision_score(y_true, y_pred, zero_division=0)),
        "recall": float(recall_score(y_true, y_pred, zero_division=0)),
        "f1": float(f1_score(y_true, y_pred, zero_division=0)),
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "tn": int(cm[0, 0]),
        "fp": int(cm[0, 1]),
        "fn": int(cm[1, 0]),
        "tp": int(cm[1, 1]),
    }


def _load_candidate_predictions() -> pd.DataFrame:
    frames: list[pd.DataFrame] = []
    for candidate in CANDIDATES:
        df = pd.read_csv(candidate["source_path"])
        subset = df[df["model_name"] == candidate["model_name"]].copy()
        subset["candidate_name"] = candidate["candidate_name"]
        subset["source_file"] = str(candidate["source_path"])
        frames.append(subset)
    return pd.concat(frames, ignore_index=True)


def build_threshold_results(predictions: pd.DataFrame) -> pd.DataFrame:
    rows: list[dict[str, object]] = []
    for (candidate_name, split), group in predictions.groupby(["candidate_name", "split"]):
        for threshold in _thresholds():
            rows.append(
                {
                    "candidate_name": candidate_name,
                    "split": split,
                    **_metrics_at_threshold(group["y_true"], group["y_probability"], threshold),
                }
            )
    return pd.DataFrame(rows)


def _pick_valid_recommendations(valid_results: pd.DataFrame) -> pd.DataFrame:
    recommendations: list[pd.Series] = []

    for candidate_name, group in valid_results.groupby("candidate_name"):
        max_f1 = group.sort_values(["f1", "recall", "precision"], ascending=[False, False, False]).iloc[0].copy()
        max_f1["recommendation_type"] = "max_f1"
        recommendations.append(max_f1)

        high_recall_pool = group[group["recall"] >= 0.80]
        if high_recall_pool.empty:
            high_recall_pool = group
        high_recall = high_recall_pool.sort_values(["f1", "recall", "precision"], ascending=[False, False, False]).iloc[0].copy()
        high_recall["recommendation_type"] = "high_recall"
        recommendations.append(high_recall)

        high_precision_pool = group[group["precision"] >= 0.80]
        if high_precision_pool.empty:
            high_precision_pool = group
        high_precision = high_precision_pool.sort_values(["f1", "precision", "recall"], ascending=[False, False, False]).iloc[0].copy()
        high_precision["recommendation_type"] = "high_precision"
        recommendations.append(high_precision)

    return pd.DataFrame(recommendations)


def build_recommendations(threshold_results: pd.DataFrame) -> pd.DataFrame:
    valid_results = threshold_results[threshold_results["split"] == "valid"]
    valid_recommendations = _pick_valid_recommendations(valid_results)

    rows: list[dict[str, object]] = []
    for recommendation in valid_recommendations.to_dict(orient="records"):
        threshold = recommendation["threshold"]
        candidate_name = recommendation["candidate_name"]
        for split in ["valid", "test"]:
            match = threshold_results[
                (threshold_results["candidate_name"] == candidate_name)
                & (threshold_results["split"] == split)
                & (threshold_results["threshold"] == threshold)
            ].iloc[0]
            row = match.to_dict()
            row["recommendation_type"] = recommendation["recommendation_type"]
            row["selected_on"] = "valid"
            rows.append(row)
    return pd.DataFrame(rows)


def _metric_delta(results: pd.DataFrame, candidate_name: str, split: str, threshold: float) -> dict[str, float]:
    default = results[
        (results["candidate_name"] == candidate_name)
        & (results["split"] == split)
        & (results["threshold"] == 0.5)
    ].iloc[0]
    selected = results[
        (results["candidate_name"] == candidate_name)
        & (results["split"] == split)
        & (results["threshold"] == threshold)
    ].iloc[0]
    return {
        "default_f1": float(default["f1"]),
        "selected_f1": float(selected["f1"]),
        "delta_f1": float(selected["f1"] - default["f1"]),
        "default_precision": float(default["precision"]),
        "selected_precision": float(selected["precision"]),
        "delta_precision": float(selected["precision"] - default["precision"]),
        "default_recall": float(default["recall"]),
        "selected_recall": float(selected["recall"]),
        "delta_recall": float(selected["recall"] - default["recall"]),
        "default_accuracy": float(default["accuracy"]),
        "selected_accuracy": float(selected["accuracy"]),
        "delta_accuracy": float(selected["accuracy"] - default["accuracy"]),
    }


def plot_threshold_curve(threshold_results: pd.DataFrame, output_path: Path) -> Path:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    valid_results = threshold_results[threshold_results["split"] == "valid"]

    fig, axes = plt.subplots(1, 2, figsize=(14, 5), sharey=True)
    for axis, (candidate_name, group) in zip(axes, valid_results.groupby("candidate_name"), strict=True):
        axis.plot(group["threshold"], group["precision"], label="Precision")
        axis.plot(group["threshold"], group["recall"], label="Recall")
        axis.plot(group["threshold"], group["f1"], label="F1")
        axis.set_title(candidate_name)
        axis.set_xlabel("Threshold")
        axis.set_ylabel("Metric")
        axis.grid(True, alpha=0.3)
        axis.legend()
    fig.tight_layout()
    fig.savefig(output_path, dpi=160)
    plt.close(fig)
    return output_path


def build_report(threshold_results: pd.DataFrame, recommendations: pd.DataFrame) -> str:
    lines = [
        "# 阈值优化报告",
        "",
        "## 设置",
        "",
        "- 候选模型：untuned CatBoost、tuned LightGBM",
        "- 数据来源：现有 valid/test 预测概率，不重新训练模型",
        "- 阈值范围：0.05 到 0.95，步长 0.01",
        "- 阈值选择：仅基于验证集；测试集只用于对照评估",
        "- 本阶段不改变模型参数，不做重新训练",
        "",
        "## 推荐阈值",
        "",
        "| candidate | type | split | threshold | Precision | Recall | F1 | Accuracy | Confusion Matrix [tn, fp, fn, tp] |",
        "| --- | --- | --- | --- | --- | --- | --- | --- | --- |",
    ]
    for row in recommendations.to_dict(orient="records"):
        lines.append(
            "| "
            + " | ".join(
                [
                    str(row["candidate_name"]),
                    str(row["recommendation_type"]),
                    str(row["split"]),
                    f"{row['threshold']:.2f}",
                    f"{row['precision']:.6f}",
                    f"{row['recall']:.6f}",
                    f"{row['f1']:.6f}",
                    f"{row['accuracy']:.6f}",
                    f"[{row['tn']}, {row['fp']}, {row['fn']}, {row['tp']}]",
                ]
            )
            + " |"
        )

    lines.extend(
        [
            "",
            "## 默认 0.5 与最大 F1 阈值对比",
            "",
            "| candidate | split | selected threshold | default F1 | selected F1 | delta F1 | default Precision | selected Precision | default Recall | selected Recall |",
            "| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |",
        ]
    )
    max_f1_recs = recommendations[
        (recommendations["recommendation_type"] == "max_f1") & (recommendations["split"].isin(["valid", "test"]))
    ]
    for row in max_f1_recs.to_dict(orient="records"):
        delta = _metric_delta(threshold_results, row["candidate_name"], row["split"], row["threshold"])
        lines.append(
            "| "
            + " | ".join(
                [
                    str(row["candidate_name"]),
                    str(row["split"]),
                    f"{row['threshold']:.2f}",
                    f"{delta['default_f1']:.6f}",
                    f"{delta['selected_f1']:.6f}",
                    f"{delta['delta_f1']:.6f}",
                    f"{delta['default_precision']:.6f}",
                    f"{delta['selected_precision']:.6f}",
                    f"{delta['default_recall']:.6f}",
                    f"{delta['selected_recall']:.6f}",
                ]
            )
            + " |"
        )

    valid_max_f1 = recommendations[
        (recommendations["recommendation_type"] == "max_f1") & (recommendations["split"] == "valid")
    ].sort_values(["f1", "precision", "recall"], ascending=[False, False, False])
    test_max_f1 = recommendations[
        (recommendations["recommendation_type"] == "max_f1") & (recommendations["split"] == "test")
    ].set_index("candidate_name")

    lines.extend(["", "## 当前最终模型候选排序建议", ""])
    for rank, row in enumerate(valid_max_f1.to_dict(orient="records"), start=1):
        test_row = test_max_f1.loc[row["candidate_name"]]
        lines.append(
            f"{rank}. {row['candidate_name']}：验证集最大 F1 阈值 {row['threshold']:.2f}，"
            f"valid F1={row['f1']:.6f}，test F1={test_row['f1']:.6f}，"
            f"test Precision={test_row['precision']:.6f}，test Recall={test_row['recall']:.6f}。"
        )
    lines.append("")
    lines.append("建议下一阶段误差分析前，将排序第一的模型作为主候选，排序第二的模型作为稳健性对照。")
    return "\n".join(lines) + "\n"


def run_threshold_optimization(
    results_path: Path = THRESHOLD_RESULTS_PATH,
    recommendations_path: Path = THRESHOLD_RECOMMENDATIONS_PATH,
    report_path: Path = THRESHOLD_REPORT_PATH,
    curve_path: Path = THRESHOLD_CURVE_PATH,
) -> tuple[Path, Path, Path, Path]:
    predictions = _load_candidate_predictions()
    threshold_results = build_threshold_results(predictions)
    recommendations = build_recommendations(threshold_results)

    results_path.parent.mkdir(parents=True, exist_ok=True)
    recommendations_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.parent.mkdir(parents=True, exist_ok=True)

    threshold_results.to_csv(results_path, index=False)
    recommendations.to_csv(recommendations_path, index=False)
    plot_threshold_curve(threshold_results, curve_path)
    report_path.write_text(build_report(threshold_results, recommendations), encoding="utf-8")

    print(f"threshold_results: {results_path}")
    print(f"recommendations: {recommendations_path}")
    print(f"report: {report_path}")
    print(f"curve: {curve_path}")
    return results_path, recommendations_path, report_path, curve_path


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Optimize thresholds from existing prediction probabilities.")
    parser.add_argument("--results", type=Path, default=THRESHOLD_RESULTS_PATH, help="Output threshold grid CSV.")
    parser.add_argument(
        "--recommendations",
        type=Path,
        default=THRESHOLD_RECOMMENDATIONS_PATH,
        help="Output threshold recommendations CSV.",
    )
    parser.add_argument("--report", type=Path, default=THRESHOLD_REPORT_PATH, help="Output markdown report.")
    parser.add_argument("--curve", type=Path, default=THRESHOLD_CURVE_PATH, help="Output threshold curve PNG.")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    run_threshold_optimization(args.results, args.recommendations, args.report, args.curve)


if __name__ == "__main__":
    main()
