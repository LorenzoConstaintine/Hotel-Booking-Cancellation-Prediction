"""Final acceptance checks for the project."""

from __future__ import annotations

import argparse
import importlib
import json
import subprocess
import sys
from datetime import datetime
from pathlib import Path

import pandas as pd

if __package__ in {None, ""}:
    sys.path.append(str(Path(__file__).resolve().parents[1]))

from src.config import FINAL_DIR, METRICS_DIR, RAW_DATA_PATH, REPORTS_DIR


FINAL_ACCEPTANCE_REPORT_PATH = REPORTS_DIR / "final_acceptance_report.md"
FINAL_ARTIFACT_INVENTORY_PATH = FINAL_DIR / "final_artifact_inventory.csv"
ACCEPTANCE_PREDICTIONS_PATH = FINAL_DIR / "acceptance_predictions.csv"

REQUIRED_FINAL_ARTIFACTS = [
    "final_model.joblib",
    "final_preprocessor.joblib",
    "final_feature_list.csv",
    "final_model_manifest.json",
    "final_metrics.json",
    "final_model_card.md",
    "final_predictions.csv",
    "threshold_recommendations.csv",
    "catboost_feature_importance.csv",
    "catboost_shap_summary.csv",
]

REQUIRED_PACKAGES = [
    "pandas",
    "sklearn",
    "catboost",
    "lightgbm",
    "xgboost",
    "optuna",
    "joblib",
    "matplotlib",
]


def _check_dependencies() -> list[dict[str, object]]:
    rows: list[dict[str, object]] = []
    for package in REQUIRED_PACKAGES:
        try:
            module = importlib.import_module(package)
            version = getattr(module, "__version__", "unknown")
            rows.append({"package": package, "available": True, "version": version})
        except Exception as exc:
            rows.append({"package": package, "available": False, "version": "", "error": str(exc)})
    return rows


def _artifact_inventory() -> pd.DataFrame:
    rows: list[dict[str, object]] = []
    for path in sorted(FINAL_DIR.glob("*")):
        if not path.is_file():
            continue
        rows.append(
            {
                "artifact": path.name,
                "path": str(path),
                "size_bytes": path.stat().st_size,
                "required": path.name in REQUIRED_FINAL_ARTIFACTS,
            }
        )
    return pd.DataFrame(rows)


def _load_json(path: Path) -> dict[str, object]:
    return json.loads(path.read_text(encoding="utf-8"))


def _check_consistency() -> dict[str, object]:
    manifest = _load_json(FINAL_DIR / "final_model_manifest.json")
    metrics = _load_json(FINAL_DIR / "final_metrics.json")
    readme = Path("README.md").read_text(encoding="utf-8")
    model_card = (FINAL_DIR / "final_model_card.md").read_text(encoding="utf-8")

    expected_strings = [
        "untuned CatBoost",
        "0.26",
        "country",
        "agent",
        "final_model.joblib",
    ]
    return {
        "manifest_model_name": manifest["final_model_name"],
        "manifest_threshold": manifest["final_threshold"],
        "metrics_model_name": metrics["model_name"],
        "metrics_threshold": metrics["threshold"],
        "readme_consistent": all(value in readme for value in expected_strings),
        "model_card_consistent": all(value in model_card for value in expected_strings),
        "manifest_metrics_consistent": (
            manifest["final_model_name"] == metrics["model_name"]
            and float(manifest["final_threshold"]) == float(metrics["threshold"])
        ),
    }


def _run_inference_check(output_path: Path = ACCEPTANCE_PREDICTIONS_PATH) -> dict[str, object]:
    command = [
        "uv",
        "run",
        "python",
        "src/inference.py",
        "--input",
        str(RAW_DATA_PATH),
        "--model",
        str(FINAL_DIR / "final_model.joblib"),
        "--output",
        str(output_path),
    ]
    completed = subprocess.run(command, check=False, capture_output=True, text=True)
    if completed.returncode != 0:
        return {
            "command": " ".join(command),
            "returncode": completed.returncode,
            "stdout": completed.stdout,
            "stderr": completed.stderr,
            "passed": False,
        }

    raw_rows = len(pd.read_csv(RAW_DATA_PATH))
    predictions = pd.read_csv(output_path)
    required_columns = {"row_index", "prediction_probability", "prediction_label", "threshold", "model_name"}
    return {
        "command": " ".join(command),
        "returncode": completed.returncode,
        "stdout": completed.stdout.strip(),
        "stderr": completed.stderr.strip(),
        "raw_rows": raw_rows,
        "prediction_rows": len(predictions),
        "required_columns": sorted(required_columns),
        "actual_columns": sorted(predictions.columns.tolist()),
        "row_count_correct": len(predictions) == raw_rows,
        "columns_correct": required_columns <= set(predictions.columns),
        "passed": len(predictions) == raw_rows and required_columns <= set(predictions.columns),
    }


def _acceptance_checklist() -> list[dict[str, object]]:
    checks = [
        ("数据审计报告完成", Path("outputs/reports/data_audit.md").exists()),
        ("泄漏字段已剔除并有说明", Path("outputs/reports/leakage_control.md").exists()),
        ("至少完成 3 个 baseline", Path("outputs/metrics/baseline_metrics.csv").exists()),
        ("至少完成 3 个强模型对比", Path("outputs/metrics/gbdt_metrics.csv").exists()),
        ("完成至少 1 轮系统调参", Path("outputs/metrics/tuning_history.csv").exists()),
        ("完成阈值优化", Path("outputs/reports/threshold_report.md").exists()),
        ("完成误差分析", Path("outputs/reports/error_analysis.md").exists()),
        ("完成模型解释", Path("outputs/reports/model_explainability.md").exists()),
        ("保存最终模型和预处理器", (FINAL_DIR / "final_model.joblib").exists() and (FINAL_DIR / "final_preprocessor.joblib").exists()),
        ("完成 README 和推理脚本", Path("README.md").exists() and Path("src/inference.py").exists()),
        ("所有结果可复现", (FINAL_DIR / "final_model_manifest.json").exists() and (FINAL_DIR / "final_metrics.json").exists()),
    ]
    return [{"item": item, "passed": passed} for item, passed in checks]


def _markdown_table(rows: list[dict[str, object]] | pd.DataFrame, columns: list[str]) -> str:
    if isinstance(rows, pd.DataFrame):
        records = rows.loc[:, columns].to_dict(orient="records") if not rows.empty else []
    else:
        records = rows
    if not records:
        return "_无数据_\n"
    lines = [
        "| " + " | ".join(columns) + " |",
        "| " + " | ".join(["---"] * len(columns)) + " |",
    ]
    for row in records:
        values = []
        for column in columns:
            value = row.get(column, "")
            if isinstance(value, float):
                values.append(f"{value:.6f}")
            else:
                values.append(str(value))
        lines.append("| " + " | ".join(values) + " |")
    return "\n".join(lines) + "\n"


def _build_report(
    dependencies: list[dict[str, object]],
    inventory: pd.DataFrame,
    consistency: dict[str, object],
    inference_check: dict[str, object],
    checklist: list[dict[str, object]],
) -> str:
    metrics = _load_json(FINAL_DIR / "final_metrics.json")
    missing_artifacts = sorted(set(REQUIRED_FINAL_ARTIFACTS) - set(inventory["artifact"].tolist()))
    all_passed = (
        all(item["passed"] for item in checklist)
        and all(row["available"] for row in dependencies)
        and not missing_artifacts
        and consistency["readme_consistent"]
        and consistency["model_card_consistent"]
        and consistency["manifest_metrics_consistent"]
        and inference_check["passed"]
    )

    lines = [
        "# 最终验收报告",
        "",
        f"- 生成时间：{datetime.now().isoformat(timespec='seconds')}",
        f"- 项目完成状态：{'通过' if all_passed else '未通过'}",
        "- 本阶段未重新训练模型，未新增调参实验，未改变最终封版方案。",
        "",
        "## 最终模型与阈值",
        "",
        f"- 最终模型：`{metrics['model_name']}`",
        f"- 最终阈值：`{metrics['threshold']}`",
        "- 最终模型文件：`outputs/final/final_model.joblib`",
        "",
        "## 最终指标",
        "",
        f"- ROC-AUC：{metrics['test_roc_auc']:.6f}",
        f"- PR-AUC：{metrics['test_pr_auc']:.6f}",
        f"- Precision：{metrics['test_precision_at_threshold']:.6f}",
        f"- Recall：{metrics['test_recall_at_threshold']:.6f}",
        f"- F1：{metrics['test_f1_at_threshold']:.6f}",
        f"- Accuracy：{metrics['test_accuracy_at_threshold']:.6f}",
        f"- Confusion Matrix [tn, fp, fn, tp]：[{metrics['test_confusion_matrix']['tn']}, {metrics['test_confusion_matrix']['fp']}, {metrics['test_confusion_matrix']['fn']}, {metrics['test_confusion_matrix']['tp']}]",
        "",
        "## 验收清单",
        "",
        _markdown_table(checklist, ["item", "passed"]),
        "## 产物清单",
        "",
        _markdown_table(inventory, ["artifact", "size_bytes", "required"]),
        "## 一致性检查",
        "",
        _markdown_table([consistency], list(consistency.keys())),
        "## 依赖检查",
        "",
        _markdown_table(dependencies, ["package", "available", "version"]),
        "## 最小可复现性验证",
        "",
        f"- 推理命令：`{inference_check['command']}`",
        f"- 返回码：{inference_check['returncode']}",
        f"- 原始行数：{inference_check.get('raw_rows', '')}",
        f"- 输出行数：{inference_check.get('prediction_rows', '')}",
        f"- 输出行数正确：{inference_check.get('row_count_correct', False)}",
        f"- 输出字段正确：{inference_check.get('columns_correct', False)}",
        "",
        "## 已知风险",
        "",
        "- `country` 和 `agent` 是高基数字段，并且在模型解释中排名靠前，存在分布漂移和新类别冷启动风险。",
        "- 阈值 `0.26` 以当前验证集最大 F1 为目标，业务成本变化时应重新评估阈值。",
        "- 当前结果基于历史时间切分，外推到新周期前需要重新检查数据分布。",
        "",
        "## 交付结论",
        "",
        f"- 是否满足交付条件：{'是' if all_passed else '否'}",
    ]
    if missing_artifacts:
        lines.append(f"- 缺失最终产物：{', '.join(missing_artifacts)}")
    else:
        lines.append("- `outputs/final/` 最终产物齐全。")
    return "\n".join(lines) + "\n"


def run_acceptance(
    report_path: Path = FINAL_ACCEPTANCE_REPORT_PATH,
    inventory_path: Path = FINAL_ARTIFACT_INVENTORY_PATH,
) -> tuple[Path, Path]:
    dependencies = _check_dependencies()
    consistency = _check_consistency()
    inference_check = _run_inference_check()
    inventory = _artifact_inventory()
    checklist = _acceptance_checklist()

    inventory.to_csv(inventory_path, index=False)
    report_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.write_text(
        _build_report(dependencies, inventory, consistency, inference_check, checklist),
        encoding="utf-8",
    )
    print(f"acceptance_report: {report_path}")
    print(f"artifact_inventory: {inventory_path}")
    print(f"inference_predictions: {ACCEPTANCE_PREDICTIONS_PATH}")
    return report_path, inventory_path


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run final acceptance checks.")
    parser.add_argument("--report", type=Path, default=FINAL_ACCEPTANCE_REPORT_PATH, help="Output report path.")
    parser.add_argument("--inventory", type=Path, default=FINAL_ARTIFACT_INVENTORY_PATH, help="Output inventory CSV.")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    run_acceptance(args.report, args.inventory)


if __name__ == "__main__":
    main()
