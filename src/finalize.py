"""Finalize the selected model for delivery."""

from __future__ import annotations

import argparse
import json
import shutil
import sys
from dataclasses import asdict
from pathlib import Path

import joblib
import pandas as pd

if __package__ in {None, ""}:
    sys.path.append(str(Path(__file__).resolve().parents[1]))

from src.config import FINAL_DIR, METRICS_DIR, MODELS_DIR


FINAL_MODEL_NAME = "untuned CatBoost"
FINAL_SOURCE_MODEL_PATH = MODELS_DIR / "gbdt_CatBoostClassifier.joblib"
FINAL_THRESHOLD = 0.26
FINAL_MODEL_PATH = FINAL_DIR / "final_model.joblib"
FINAL_PREPROCESSOR_PATH = FINAL_DIR / "final_preprocessor.joblib"
FINAL_FEATURE_LIST_PATH = FINAL_DIR / "final_feature_list.csv"
FINAL_MANIFEST_PATH = FINAL_DIR / "final_model_manifest.json"
FINAL_METRICS_PATH = FINAL_DIR / "final_metrics.json"
FINAL_MODEL_CARD_PATH = FINAL_DIR / "final_model_card.md"


def _load_final_metrics() -> dict[str, object]:
    gbdt_metrics = pd.read_csv(METRICS_DIR / "gbdt_metrics.csv")
    threshold_recommendations = pd.read_csv(METRICS_DIR / "threshold_recommendations.csv")
    test_roc = gbdt_metrics[
        (gbdt_metrics["model_name"] == "CatBoostClassifier") & (gbdt_metrics["split"] == "test")
    ].iloc[0]
    final_threshold_metrics = threshold_recommendations[
        (threshold_recommendations["candidate_name"] == FINAL_MODEL_NAME)
        & (threshold_recommendations["recommendation_type"] == "max_f1")
        & (threshold_recommendations["split"] == "test")
    ].iloc[0]
    return {
        "model_name": FINAL_MODEL_NAME,
        "threshold": FINAL_THRESHOLD,
        "test_roc_auc": float(test_roc["roc_auc"]),
        "test_pr_auc": float(test_roc["pr_auc"]),
        "test_precision_at_threshold": float(final_threshold_metrics["precision"]),
        "test_recall_at_threshold": float(final_threshold_metrics["recall"]),
        "test_f1_at_threshold": float(final_threshold_metrics["f1"]),
        "test_accuracy_at_threshold": float(final_threshold_metrics["accuracy"]),
        "test_confusion_matrix": {
            "tn": int(final_threshold_metrics["tn"]),
            "fp": int(final_threshold_metrics["fp"]),
            "fn": int(final_threshold_metrics["fn"]),
            "tp": int(final_threshold_metrics["tp"]),
        },
    }


def _feature_list(preprocessor: object) -> pd.DataFrame:
    rows: list[dict[str, object]] = []
    numeric = set(preprocessor.numeric_columns)
    categorical = set(preprocessor.categorical_columns)
    for index, feature in enumerate(preprocessor.feature_columns, start=1):
        if feature in numeric:
            feature_type = "numeric"
        elif feature in categorical:
            feature_type = "categorical"
        else:
            feature_type = "engineered_or_encoded"
        rows.append({"position": index, "feature": feature, "feature_type": feature_type})
    return pd.DataFrame(rows)


def _build_model_card(manifest: dict[str, object], metrics: dict[str, object]) -> str:
    return f"""# 最终模型说明

## 最终选择

- 最终主模型：`{FINAL_MODEL_NAME}`
- 最终阈值：`{FINAL_THRESHOLD}`
- 最终模型文件：`outputs/final/final_model.joblib`
- 最终预处理器：`outputs/final/final_preprocessor.joblib`
- 最终特征清单：`outputs/final/final_feature_list.csv`

## 模型选择依据

阶段 11 和阶段 12 的结果显示，`untuned CatBoost @ threshold=0.26` 在测试集 F1 和准确率上略优于 `tuned LightGBM @ threshold=0.23`，同时 FP 更少，整体更保守，因此作为最终主模型封版。

## 最终测试集指标

- ROC-AUC：{metrics["test_roc_auc"]:.6f}
- PR-AUC：{metrics["test_pr_auc"]:.6f}
- Precision：{metrics["test_precision_at_threshold"]:.6f}
- Recall：{metrics["test_recall_at_threshold"]:.6f}
- F1：{metrics["test_f1_at_threshold"]:.6f}
- Accuracy：{metrics["test_accuracy_at_threshold"]:.6f}
- Confusion Matrix [tn, fp, fn, tp]：[{metrics["test_confusion_matrix"]["tn"]}, {metrics["test_confusion_matrix"]["fp"]}, {metrics["test_confusion_matrix"]["fn"]}, {metrics["test_confusion_matrix"]["tp"]}]

## 阈值说明

最终阈值 `0.26` 来自阶段 11 的验证集最大 F1 阈值搜索。阈值搜索范围为 0.05 到 0.95，步长 0.01。测试集仅用于最终对照评估。

## 预处理与特征

- 时间切分保持阶段 05 的规则。
- 泄漏控制保持阶段 04 的规则。
- 特征工程版本：`features_v1`
- 编码策略：CatBoost 原生类别特征。
- 异常值策略：`winsorize_1_99`
- 缩放策略：`none`
- 保留完全重复行，保持原始数据分布。

## 必删泄漏列

- `reservation_status`
- `reservation_status_date`

## 已知风险

- `country` 和 `agent` 是高基数字段，并且在 CatBoost 与 LightGBM 的重要特征 Top 20 中都排名靠前。
- 这意味着模型可能对国家/地区分布、代理编号分布和新类别冷启动较敏感。
- 本阶段不重训模型；部署或外推到新数据前，应监控这些字段的分布漂移和未知类别占比。

## 推理命令

```bash
uv run python src/inference.py --input data/raw/hotel_bookings.csv --output outputs/final/final_predictions.csv
```

## 产物清单

```json
{json.dumps(manifest, indent=2, ensure_ascii=False)}
```
"""


def run_finalization(final_dir: Path = FINAL_DIR) -> tuple[Path, Path, Path, Path, Path]:
    final_dir.mkdir(parents=True, exist_ok=True)
    bundle = joblib.load(FINAL_SOURCE_MODEL_PATH)
    model = bundle["model"]
    preprocessor = bundle["preprocessor"]
    metrics = _load_final_metrics()

    final_bundle = {
        "model": model,
        "preprocessor": preprocessor,
        "threshold": FINAL_THRESHOLD,
        "model_name": FINAL_MODEL_NAME,
        "source_model_path": str(FINAL_SOURCE_MODEL_PATH),
        "preprocessing_config": bundle.get("preprocessing_config"),
        "params": bundle.get("params"),
        "metrics": metrics,
    }
    joblib.dump(final_bundle, FINAL_MODEL_PATH)
    joblib.dump(preprocessor, FINAL_PREPROCESSOR_PATH)
    _feature_list(preprocessor).to_csv(FINAL_FEATURE_LIST_PATH, index=False)

    manifest = {
        "final_model_name": FINAL_MODEL_NAME,
        "final_threshold": FINAL_THRESHOLD,
        "final_model_path": str(FINAL_MODEL_PATH),
        "final_preprocessor_path": str(FINAL_PREPROCESSOR_PATH),
        "final_feature_list_path": str(FINAL_FEATURE_LIST_PATH),
        "source_model_path": str(FINAL_SOURCE_MODEL_PATH),
        "leakage_columns": ["reservation_status", "reservation_status_date"],
        "feature_version": preprocessor.config.feature_config.version,
        "feature_mode": preprocessor.config.feature_mode,
        "encoding_strategy": preprocessor.config.encoding_strategy,
        "outlier_strategy": preprocessor.config.outlier_strategy,
        "scaling_strategy": preprocessor.config.scaling_strategy,
        "duplicate_row_policy": "keep_duplicates_to_preserve_original_distribution",
    }
    FINAL_MANIFEST_PATH.write_text(json.dumps(manifest, indent=2, ensure_ascii=False), encoding="utf-8")
    FINAL_METRICS_PATH.write_text(json.dumps(metrics, indent=2, ensure_ascii=False), encoding="utf-8")
    FINAL_MODEL_CARD_PATH.write_text(_build_model_card(manifest, metrics), encoding="utf-8")

    for source in [
        METRICS_DIR / "threshold_recommendations.csv",
        METRICS_DIR / "catboost_feature_importance.csv",
        METRICS_DIR / "catboost_shap_summary.csv",
    ]:
        if source.exists():
            shutil.copy2(source, final_dir / source.name)

    print(f"final_model: {FINAL_MODEL_PATH}")
    print(f"final_preprocessor: {FINAL_PREPROCESSOR_PATH}")
    print(f"final_feature_list: {FINAL_FEATURE_LIST_PATH}")
    print(f"final_manifest: {FINAL_MANIFEST_PATH}")
    print(f"final_model_card: {FINAL_MODEL_CARD_PATH}")
    return FINAL_MODEL_PATH, FINAL_PREPROCESSOR_PATH, FINAL_FEATURE_LIST_PATH, FINAL_MANIFEST_PATH, FINAL_MODEL_CARD_PATH


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Create final delivery artifacts.")
    parser.add_argument("--final-dir", type=Path, default=FINAL_DIR, help="Final artifact directory.")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    run_finalization(args.final_dir)


if __name__ == "__main__":
    main()
