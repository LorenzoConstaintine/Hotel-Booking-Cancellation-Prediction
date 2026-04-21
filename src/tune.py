"""Hyperparameter tuning entrypoint."""

from __future__ import annotations

import argparse
import json
import sys
import time
from dataclasses import asdict
from pathlib import Path

import joblib
import optuna
import pandas as pd
from catboost import CatBoostClassifier
from lightgbm import LGBMClassifier
from xgboost import XGBClassifier

if __package__ in {None, ""}:
    sys.path.append(str(Path(__file__).resolve().parents[1]))

from src.config import METRICS_DIR, MODELS_DIR, RAW_DATA_PATH, REPORTS_DIR, SPLIT_INFO_PATH, TARGET_COLUMN
from src.evaluate import evaluate_binary_classifier, predict_with_timing
from src.preprocess import PreprocessingConfig, fit_preprocessor, load_split_indices, transform


TUNING_HISTORY_PATH = METRICS_DIR / "tuning_history.csv"
TUNING_BEST_PARAMS_PATH = METRICS_DIR / "tuning_best_params.json"
TUNING_METRICS_PATH = METRICS_DIR / "tuning_best_metrics.csv"
TUNING_PREDICTIONS_PATH = METRICS_DIR / "tuning_predictions.csv"
TUNING_REPORT_PATH = REPORTS_DIR / "tuning_report.md"


def _load_split_data(input_path: Path, split_info_path: Path) -> tuple[pd.DataFrame, dict[str, list[int]]]:
    df = pd.read_csv(input_path)
    split_indices = load_split_indices(split_info_path)
    return df, split_indices


def _preprocessing_config_for_model(model_name: str) -> PreprocessingConfig:
    if model_name == "CatBoostClassifier":
        return PreprocessingConfig(encoding_strategy="catboost", scaling_strategy="none")
    return PreprocessingConfig(encoding_strategy="label", scaling_strategy="none")


def _prepare_model_data(
    df: pd.DataFrame,
    split_indices: dict[str, list[int]],
    model_name: str,
) -> tuple[PreprocessingConfig, object, pd.DataFrame, pd.Series, pd.DataFrame, pd.Series, pd.DataFrame, pd.Series]:
    config = _preprocessing_config_for_model(model_name)
    preprocessor = fit_preprocessor(df, split_indices["train"], config)
    return (
        config,
        preprocessor,
        transform(df.loc[split_indices["train"]], preprocessor),
        df.loc[split_indices["train"], TARGET_COLUMN],
        transform(df.loc[split_indices["valid"]], preprocessor),
        df.loc[split_indices["valid"], TARGET_COLUMN],
        transform(df.loc[split_indices["test"]], preprocessor),
        df.loc[split_indices["test"], TARGET_COLUMN],
    )


def _suggest_params(trial: optuna.Trial, model_name: str) -> dict[str, object]:
    if model_name == "CatBoostClassifier":
        return {
            "iterations": trial.suggest_int("iterations", 300, 700, step=100),
            "depth": trial.suggest_int("depth", 4, 8),
            "learning_rate": trial.suggest_float("learning_rate", 0.025, 0.12, log=True),
            "l2_leaf_reg": trial.suggest_float("l2_leaf_reg", 1.0, 10.0, log=True),
            "bagging_temperature": trial.suggest_float("bagging_temperature", 0.0, 1.0),
            "random_strength": trial.suggest_float("random_strength", 0.0, 2.0),
        }
    if model_name == "LightGBM":
        return {
            "n_estimators": trial.suggest_int("n_estimators", 300, 700, step=100),
            "num_leaves": trial.suggest_int("num_leaves", 24, 96),
            "max_depth": trial.suggest_int("max_depth", 4, 10),
            "learning_rate": trial.suggest_float("learning_rate", 0.025, 0.12, log=True),
            "min_child_samples": trial.suggest_int("min_child_samples", 20, 100),
            "feature_fraction": trial.suggest_float("feature_fraction", 0.75, 1.0),
            "bagging_fraction": trial.suggest_float("bagging_fraction", 0.75, 1.0),
            "lambda_l1": trial.suggest_float("lambda_l1", 1e-8, 5.0, log=True),
            "lambda_l2": trial.suggest_float("lambda_l2", 1e-8, 5.0, log=True),
        }
    if model_name == "XGBoost":
        return {
            "n_estimators": trial.suggest_int("n_estimators", 300, 600, step=100),
            "max_depth": trial.suggest_int("max_depth", 4, 8),
            "learning_rate": trial.suggest_float("learning_rate", 0.025, 0.12, log=True),
            "min_child_weight": trial.suggest_float("min_child_weight", 1.0, 8.0),
            "subsample": trial.suggest_float("subsample", 0.75, 1.0),
            "colsample_bytree": trial.suggest_float("colsample_bytree", 0.75, 1.0),
            "reg_alpha": trial.suggest_float("reg_alpha", 1e-8, 3.0, log=True),
            "reg_lambda": trial.suggest_float("reg_lambda", 1e-8, 5.0, log=True),
        }
    raise ValueError(f"Unknown model_name={model_name}")


def _build_model(model_name: str, params: dict[str, object]) -> object:
    if model_name == "CatBoostClassifier":
        return CatBoostClassifier(
            **params,
            loss_function="Logloss",
            eval_metric="AUC",
            random_seed=42,
            verbose=False,
            allow_writing_files=False,
        )
    if model_name == "LightGBM":
        return LGBMClassifier(
            **params,
            objective="binary",
            random_state=42,
            n_jobs=-1,
            verbose=-1,
        )
    if model_name == "XGBoost":
        return XGBClassifier(
            **params,
            objective="binary:logistic",
            eval_metric="auc",
            random_state=42,
            n_jobs=-1,
            tree_method="hist",
        )
    raise ValueError(f"Unknown model_name={model_name}")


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
        model.fit(x_train, y_train, eval_set=(x_valid, y_valid), cat_features=cat_feature_indices, use_best_model=True)
    elif model_name == "LightGBM":
        model.fit(x_train, y_train, eval_set=[(x_valid, y_valid)], eval_metric="auc")
    elif model_name == "XGBoost":
        model.fit(x_train, y_train, eval_set=[(x_valid, y_valid)], verbose=False)
    else:
        model.fit(x_train, y_train)
    return time.perf_counter() - start


def _objective_factory(
    model_name: str,
    x_train: pd.DataFrame,
    y_train: pd.Series,
    x_valid: pd.DataFrame,
    y_valid: pd.Series,
    categorical_columns: list[str],
) -> tuple[object, list[dict[str, object]]]:
    history_rows: list[dict[str, object]] = []

    def objective(trial: optuna.Trial) -> float:
        params = _suggest_params(trial, model_name)
        model = _build_model(model_name, params)
        train_time = _fit_model(model_name, model, x_train, y_train, x_valid, y_valid, categorical_columns)
        prediction = predict_with_timing(model, x_valid)
        metrics = evaluate_binary_classifier(y_valid, prediction.probabilities, prediction.labels)
        history_rows.append(
            {
                "model_name": model_name,
                "trial_number": trial.number,
                "train_time_seconds": train_time,
                "inference_time_seconds": prediction.inference_time_seconds,
                **metrics,
                **{f"param_{key}": value for key, value in params.items()},
            }
        )
        return float(metrics["roc_auc"])

    return objective, history_rows


def _evaluate_best_model(
    model_name: str,
    model: object,
    preprocessor: object,
    config: PreprocessingConfig,
    split_indices: dict[str, list[int]],
    x_valid: pd.DataFrame,
    y_valid: pd.Series,
    x_test: pd.DataFrame,
    y_test: pd.Series,
) -> tuple[list[dict[str, object]], list[dict[str, object]]]:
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
    return rows, prediction_rows


def _load_gbdt_baseline_metrics(path: Path = METRICS_DIR / "gbdt_metrics.csv") -> pd.DataFrame:
    return pd.read_csv(path)


def build_tuning_report(best_metrics: pd.DataFrame, baseline_metrics: pd.DataFrame, best_params: dict[str, object]) -> str:
    lines = [
        "# 系统调参报告",
        "",
        "## 调参设置",
        "",
        "- 调参工具：Optuna",
        "- 优化目标：valid ROC-AUC",
        "- 阈值策略：固定 0.5，本阶段不做阈值优化",
        "- 切分、泄漏控制、特征集和评估函数保持与阶段 09 一致",
        "- 搜索规模：CatBoost 和 LightGBM 为主，XGBoost 轻量对照",
        "",
        "## 调参前后对比",
        "",
        "| model | split | baseline ROC-AUC | tuned ROC-AUC | delta ROC-AUC | baseline F1 | tuned F1 | delta F1 | tuned Precision | tuned Recall | tuned PR-AUC |",
        "| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |",
    ]
    for row in best_metrics.to_dict(orient="records"):
        base = baseline_metrics[
            (baseline_metrics["model_name"] == row["model_name"]) & (baseline_metrics["split"] == row["split"])
        ].iloc[0]
        lines.append(
            "| "
            + " | ".join(
                [
                    str(row["model_name"]),
                    str(row["split"]),
                    f"{base['roc_auc']:.6f}",
                    f"{row['roc_auc']:.6f}",
                    f"{row['roc_auc'] - base['roc_auc']:.6f}",
                    f"{base['f1']:.6f}",
                    f"{row['f1']:.6f}",
                    f"{row['f1'] - base['f1']:.6f}",
                    f"{row['precision']:.6f}",
                    f"{row['recall']:.6f}",
                    f"{row['pr_auc']:.6f}",
                ]
            )
            + " |"
        )

    lines.extend(["", "## 最佳参数摘要", ""])
    for model_name, payload in best_params.items():
        lines.extend([f"### {model_name}", "", f"- best_value_valid_roc_auc：{payload['best_value']:.6f}", ""])
        for key, value in payload["params"].items():
            lines.append(f"- `{key}`: `{value}`")
        lines.append("")
    return "\n".join(lines).rstrip() + "\n"


def run_tuning(
    input_path: Path = RAW_DATA_PATH,
    split_info_path: Path = SPLIT_INFO_PATH,
    history_path: Path = TUNING_HISTORY_PATH,
    params_path: Path = TUNING_BEST_PARAMS_PATH,
    metrics_path: Path = TUNING_METRICS_PATH,
    predictions_path: Path = TUNING_PREDICTIONS_PATH,
    report_path: Path = TUNING_REPORT_PATH,
    catboost_trials: int = 12,
    lightgbm_trials: int = 16,
    xgboost_trials: int = 6,
) -> tuple[Path, Path, Path, Path, Path]:
    optuna.logging.set_verbosity(optuna.logging.WARNING)
    df, split_indices = _load_split_data(input_path, split_info_path)
    trial_plan = {
        "CatBoostClassifier": catboost_trials,
        "LightGBM": lightgbm_trials,
        "XGBoost": xgboost_trials,
    }

    all_history_rows: list[dict[str, object]] = []
    all_metric_rows: list[dict[str, object]] = []
    all_prediction_rows: list[dict[str, object]] = []
    best_params: dict[str, object] = {}

    for model_name, n_trials in trial_plan.items():
        print(f"tuning: {model_name} trials={n_trials}")
        (
            config,
            preprocessor,
            x_train,
            y_train,
            x_valid,
            y_valid,
            x_test,
            y_test,
        ) = _prepare_model_data(df, split_indices, model_name)
        objective, history_rows = _objective_factory(
            model_name,
            x_train,
            y_train,
            x_valid,
            y_valid,
            preprocessor.categorical_columns,
        )
        study = optuna.create_study(direction="maximize", study_name=f"{model_name}_valid_roc_auc")
        study.optimize(objective, n_trials=n_trials)
        all_history_rows.extend(history_rows)

        best_model = _build_model(model_name, study.best_params)
        best_train_time = _fit_model(
            model_name,
            best_model,
            x_train,
            y_train,
            x_valid,
            y_valid,
            preprocessor.categorical_columns,
        )
        metric_rows, prediction_rows = _evaluate_best_model(
            model_name,
            best_model,
            preprocessor,
            config,
            split_indices,
            x_valid,
            y_valid,
            x_test,
            y_test,
        )
        for row in metric_rows:
            row["train_time_seconds"] = best_train_time
        all_metric_rows.extend(metric_rows)
        all_prediction_rows.extend(prediction_rows)

        model_path = MODELS_DIR / f"tuned_{model_name}.joblib"
        joblib.dump(
            {
                "model": best_model,
                "preprocessor": preprocessor,
                "preprocessing_config": asdict(config),
                "params": study.best_params,
                "best_value": study.best_value,
            },
            model_path,
        )
        best_params[model_name] = {
            "best_value": study.best_value,
            "params": study.best_params,
            "model_path": str(model_path),
            "n_trials": n_trials,
        }

    history_df = pd.DataFrame(all_history_rows)
    best_metrics_df = pd.DataFrame(all_metric_rows)
    predictions_df = pd.DataFrame(all_prediction_rows)
    baseline_metrics = _load_gbdt_baseline_metrics()

    history_path.parent.mkdir(parents=True, exist_ok=True)
    params_path.parent.mkdir(parents=True, exist_ok=True)
    metrics_path.parent.mkdir(parents=True, exist_ok=True)
    predictions_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.parent.mkdir(parents=True, exist_ok=True)

    history_df.to_csv(history_path, index=False)
    best_metrics_df.to_csv(metrics_path, index=False)
    predictions_df.to_csv(predictions_path, index=False)
    params_path.write_text(json.dumps(best_params, indent=2, ensure_ascii=False), encoding="utf-8")
    report_path.write_text(build_tuning_report(best_metrics_df, baseline_metrics, best_params), encoding="utf-8")

    print(f"history: {history_path}")
    print(f"best_params: {params_path}")
    print(f"metrics: {metrics_path}")
    print(f"predictions: {predictions_path}")
    print(f"report: {report_path}")
    return history_path, params_path, metrics_path, predictions_path, report_path


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Tune GBDT models with Optuna.")
    parser.add_argument("--input", type=Path, default=RAW_DATA_PATH, help="Input CSV path.")
    parser.add_argument("--split-info", type=Path, default=SPLIT_INFO_PATH, help="Split info JSON path.")
    parser.add_argument("--catboost-trials", type=int, default=12, help="CatBoost trial count.")
    parser.add_argument("--lightgbm-trials", type=int, default=16, help="LightGBM trial count.")
    parser.add_argument("--xgboost-trials", type=int, default=6, help="XGBoost trial count.")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    run_tuning(
        input_path=args.input,
        split_info_path=args.split_info,
        catboost_trials=args.catboost_trials,
        lightgbm_trials=args.lightgbm_trials,
        xgboost_trials=args.xgboost_trials,
    )


if __name__ == "__main__":
    main()
