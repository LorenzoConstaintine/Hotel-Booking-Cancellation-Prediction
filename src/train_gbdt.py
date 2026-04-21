"""Gradient boosting model training entrypoint."""

from __future__ import annotations

import argparse
import json
import sys
import time
from dataclasses import asdict
from pathlib import Path

import joblib
import pandas as pd
from catboost import CatBoostClassifier
from lightgbm import LGBMClassifier
from xgboost import XGBClassifier

if __package__ in {None, ""}:
    sys.path.append(str(Path(__file__).resolve().parents[1]))

from src.config import METRICS_DIR, MODELS_DIR, RAW_DATA_PATH, REPORTS_DIR, SPLIT_INFO_PATH, TARGET_COLUMN
from src.evaluate import evaluate_binary_classifier, predict_with_timing
from src.preprocess import PreprocessingConfig, fit_preprocessor, load_split_indices, transform


GBDT_METRICS_PATH = METRICS_DIR / "gbdt_metrics.csv"
GBDT_REPORT_PATH = REPORTS_DIR / "gbdt_report.md"
GBDT_PREDICTIONS_PATH = METRICS_DIR / "gbdt_predictions.csv"
GBDT_PARAMS_PATH = METRICS_DIR / "gbdt_best_params.json"


def _load_split_data(input_path: Path, split_info_path: Path) -> tuple[pd.DataFrame, dict[str, list[int]]]:
    df = pd.read_csv(input_path)
    split_indices = load_split_indices(split_info_path)
    return df, split_indices


def _preprocessing_config_for_model(model_name: str) -> PreprocessingConfig:
    if model_name == "CatBoostClassifier":
        return PreprocessingConfig(encoding_strategy="catboost", scaling_strategy="none")
    return PreprocessingConfig(encoding_strategy="label", scaling_strategy="none")


def _build_model(model_name: str) -> object:
    if model_name == "CatBoostClassifier":
        return CatBoostClassifier(
            iterations=500,
            learning_rate=0.05,
            depth=6,
            loss_function="Logloss",
            eval_metric="AUC",
            random_seed=42,
            verbose=False,
            allow_writing_files=False,
        )
    if model_name == "LightGBM":
        return LGBMClassifier(
            n_estimators=500,
            learning_rate=0.05,
            num_leaves=31,
            subsample=0.9,
            colsample_bytree=0.9,
            objective="binary",
            random_state=42,
            n_jobs=-1,
            verbose=-1,
        )
    if model_name == "XGBoost":
        return XGBClassifier(
            n_estimators=500,
            learning_rate=0.05,
            max_depth=6,
            subsample=0.9,
            colsample_bytree=0.9,
            objective="binary:logistic",
            eval_metric="auc",
            random_state=42,
            n_jobs=-1,
            tree_method="hist",
        )
    raise ValueError(f"Unknown GBDT model: {model_name}")


def _fit_model(
    model_name: str,
    model: object,
    x_train: pd.DataFrame,
    y_train: pd.Series,
    x_valid: pd.DataFrame,
    y_valid: pd.Series,
    categorical_columns: list[str],
) -> float:
    start = time.perf_counter()
    if model_name == "CatBoostClassifier":
        cat_feature_indices = [x_train.columns.get_loc(column) for column in categorical_columns if column in x_train.columns]
        model.fit(
            x_train,
            y_train,
            eval_set=(x_valid, y_valid),
            cat_features=cat_feature_indices,
            use_best_model=True,
        )
    elif model_name == "LightGBM":
        model.fit(x_train, y_train, eval_set=[(x_valid, y_valid)], eval_metric="auc")
    elif model_name == "XGBoost":
        model.fit(x_train, y_train, eval_set=[(x_valid, y_valid)], verbose=False)
    else:
        model.fit(x_train, y_train)
    return time.perf_counter() - start


def _best_params(model_name: str, model: object) -> dict[str, object]:
    params = model.get_params()
    if model_name == "CatBoostClassifier":
        params = model.get_all_params()
        params["best_iteration"] = int(model.get_best_iteration() or 0)
    elif model_name == "LightGBM" and hasattr(model, "best_iteration_"):
        params["best_iteration"] = int(model.best_iteration_ or params.get("n_estimators", 0))
    elif model_name == "XGBoost" and hasattr(model, "best_iteration"):
        params["best_iteration"] = int(model.best_iteration or 0)
    return {key: value for key, value in params.items() if isinstance(value, (str, int, float, bool, type(None)))}


def _train_one_model(
    model_name: str,
    df: pd.DataFrame,
    split_indices: dict[str, list[int]],
) -> tuple[list[dict[str, object]], list[dict[str, object]], Path, dict[str, object]]:
    config = _preprocessing_config_for_model(model_name)
    preprocessor = fit_preprocessor(df, split_indices["train"], config)

    x_train = transform(df.loc[split_indices["train"]], preprocessor)
    y_train = df.loc[split_indices["train"], TARGET_COLUMN]
    x_valid = transform(df.loc[split_indices["valid"]], preprocessor)
    y_valid = df.loc[split_indices["valid"], TARGET_COLUMN]
    x_test = transform(df.loc[split_indices["test"]], preprocessor)
    y_test = df.loc[split_indices["test"], TARGET_COLUMN]

    model = _build_model(model_name)
    train_time_seconds = _fit_model(
        model_name,
        model,
        x_train,
        y_train,
        x_valid,
        y_valid,
        preprocessor.categorical_columns,
    )

    rows: list[dict[str, object]] = []
    prediction_rows: list[dict[str, object]] = []
    for split_name, x_split, y_split, indices in [
        ("valid", x_valid, y_valid, split_indices["valid"]),
        ("test", x_test, y_test, split_indices["test"]),
    ]:
        prediction = predict_with_timing(model, x_split)
        metrics = evaluate_binary_classifier(y_split, prediction.probabilities, prediction.labels)
        rows.append(
            {
                "model_name": model_name,
                "split": split_name,
                "feature_mode": config.feature_mode,
                "encoding_strategy": config.encoding_strategy,
                "scaling_strategy": config.scaling_strategy,
                "feature_version": config.feature_config.version,
                "train_time_seconds": train_time_seconds,
                "inference_time_seconds": prediction.inference_time_seconds,
                **metrics,
            }
        )
        prediction_rows.extend(
            {
                "model_name": model_name,
                "split": split_name,
                "row_index": int(index),
                "y_true": int(y_true),
                "y_probability": float(probability),
                "y_pred": int(label),
            }
            for index, y_true, probability, label in zip(
                indices,
                y_split,
                prediction.probabilities,
                prediction.labels,
                strict=True,
            )
        )

    model_path = MODELS_DIR / f"gbdt_{model_name}.joblib"
    model_path.parent.mkdir(parents=True, exist_ok=True)
    params = _best_params(model_name, model)
    joblib.dump({"model": model, "preprocessor": preprocessor, "preprocessing_config": asdict(config), "params": params}, model_path)
    return rows, prediction_rows, model_path, params


def build_gbdt_report(metrics_df: pd.DataFrame, model_paths: dict[str, Path]) -> str:
    lines = [
        "# 强模型训练报告",
        "",
        "## 训练设置",
        "",
        "- 数据切分：复用 `outputs/metrics/split_info.json` 的时间切分",
        "- 特征版本：`features_v1`",
        "- 重复行策略：保留重复行，保持原始数据分布",
        "- 泄漏控制：`reservation_status`、`reservation_status_date` 不进入特征",
        "- CatBoost 使用原生类别特征；LightGBM 和 XGBoost 使用 label encoding 对照。",
        "",
        "## 模型文件",
        "",
        "| model | path |",
        "| --- | --- |",
    ]
    for model_name, path in model_paths.items():
        lines.append(f"| {model_name} | `{path}` |")

    lines.extend(
        [
            "",
            "## 指标汇总",
            "",
            "| model | split | ROC-AUC | F1 | Precision | Recall | PR-AUC | Accuracy | Confusion Matrix [tn, fp, fn, tp] | train_s | infer_s |",
            "| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |",
        ]
    )
    for row in metrics_df.to_dict(orient="records"):
        lines.append(
            "| "
            + " | ".join(
                [
                    str(row["model_name"]),
                    str(row["split"]),
                    f"{row['roc_auc']:.6f}",
                    f"{row['f1']:.6f}",
                    f"{row['precision']:.6f}",
                    f"{row['recall']:.6f}",
                    f"{row['pr_auc']:.6f}",
                    f"{row['accuracy']:.6f}",
                    f"[{row['tn']}, {row['fp']}, {row['fn']}, {row['tp']}]",
                    f"{row['train_time_seconds']:.3f}",
                    f"{row['inference_time_seconds']:.3f}",
                ]
            )
            + " |"
        )
    return "\n".join(lines) + "\n"


def run_gbdt_models(
    input_path: Path = RAW_DATA_PATH,
    split_info_path: Path = SPLIT_INFO_PATH,
    metrics_path: Path = GBDT_METRICS_PATH,
    report_path: Path = GBDT_REPORT_PATH,
    predictions_path: Path = GBDT_PREDICTIONS_PATH,
    params_path: Path = GBDT_PARAMS_PATH,
) -> tuple[Path, Path, Path, Path]:
    df, split_indices = _load_split_data(input_path, split_info_path)
    model_names = ["CatBoostClassifier", "LightGBM", "XGBoost"]

    all_metric_rows: list[dict[str, object]] = []
    all_prediction_rows: list[dict[str, object]] = []
    model_paths: dict[str, Path] = {}
    params_by_model: dict[str, dict[str, object]] = {}

    for model_name in model_names:
        print(f"training: {model_name}")
        metric_rows, prediction_rows, model_path, params = _train_one_model(model_name, df, split_indices)
        all_metric_rows.extend(metric_rows)
        all_prediction_rows.extend(prediction_rows)
        model_paths[model_name] = model_path
        params_by_model[model_name] = params

    metrics_df = pd.DataFrame(all_metric_rows)
    predictions_df = pd.DataFrame(all_prediction_rows)

    metrics_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.parent.mkdir(parents=True, exist_ok=True)
    predictions_path.parent.mkdir(parents=True, exist_ok=True)
    params_path.parent.mkdir(parents=True, exist_ok=True)
    metrics_df.to_csv(metrics_path, index=False)
    predictions_df.to_csv(predictions_path, index=False)
    report_path.write_text(build_gbdt_report(metrics_df, model_paths), encoding="utf-8")
    params_path.write_text(json.dumps(params_by_model, indent=2, ensure_ascii=False), encoding="utf-8")

    print(f"metrics: {metrics_path}")
    print(f"report: {report_path}")
    print(f"predictions: {predictions_path}")
    print(f"params: {params_path}")
    return metrics_path, report_path, predictions_path, params_path


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train GBDT models.")
    parser.add_argument("--input", type=Path, default=RAW_DATA_PATH, help="Input CSV path.")
    parser.add_argument("--split-info", type=Path, default=SPLIT_INFO_PATH, help="Split info JSON path.")
    parser.add_argument("--metrics", type=Path, default=GBDT_METRICS_PATH, help="Output metrics CSV path.")
    parser.add_argument("--report", type=Path, default=GBDT_REPORT_PATH, help="Output report path.")
    parser.add_argument("--predictions", type=Path, default=GBDT_PREDICTIONS_PATH, help="Output predictions CSV.")
    parser.add_argument("--params", type=Path, default=GBDT_PARAMS_PATH, help="Output model parameters JSON.")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    run_gbdt_models(args.input, args.split_info, args.metrics, args.report, args.predictions, args.params)


if __name__ == "__main__":
    main()
