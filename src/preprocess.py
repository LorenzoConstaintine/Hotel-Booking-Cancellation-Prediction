"""Preprocessing pipeline utilities."""

from __future__ import annotations

import argparse
import json
import sys
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Literal

import joblib
import numpy as np
import pandas as pd
from sklearn.preprocessing import OneHotEncoder, RobustScaler, StandardScaler

if __package__ in {None, ""}:
    sys.path.append(str(Path(__file__).resolve().parents[1]))

from src.config import (
    FEATURE_INFO_PATH,
    METRICS_DIR,
    PREPROCESSOR_PATH,
    RAW_DATA_PATH,
    REPORTS_DIR,
    SPLIT_INFO_PATH,
    TARGET_COLUMN,
)
from src.features import FeatureEngineeringConfig, apply_feature_engineering, write_feature_metadata
from src.leakage import get_feature_columns


EncodingStrategy = Literal["onehot", "label", "catboost"]
OutlierStrategy = Literal["none", "winsorize_1_99", "winsorize_0.5_99.5"]
ScalingStrategy = Literal["none", "standard_scaler", "robust_scaler"]

HIGH_CARDINALITY_COLUMNS = ["country", "agent", "company"]
SPECIAL_CATEGORY_FILL_VALUES = {"agent": "NoAgent", "company": "NoCompany"}
OUTLIER_COLUMNS = [
    "adr",
    "lead_time",
    "stays_in_week_nights",
    "stays_in_weekend_nights",
    "adults",
    "children",
    "babies",
]


@dataclass
class PreprocessingConfig:
    feature_mode: str = "strict_features"
    encoding_strategy: EncodingStrategy = "onehot"
    outlier_strategy: OutlierStrategy = "winsorize_1_99"
    scaling_strategy: ScalingStrategy = "none"
    feature_config: FeatureEngineeringConfig = field(default_factory=FeatureEngineeringConfig)
    high_cardinality_columns: list[str] = field(default_factory=lambda: HIGH_CARDINALITY_COLUMNS.copy())


@dataclass
class FittedPreprocessor:
    config: PreprocessingConfig
    feature_columns: list[str]
    numeric_columns: list[str]
    categorical_columns: list[str]
    numeric_medians: dict[str, float]
    outlier_bounds: dict[str, dict[str, float]]
    category_mappings: dict[str, dict[str, int]]
    high_cardinality_frequencies: dict[str, dict[str, float]]
    onehot_columns: list[str]
    onehot_encoder: OneHotEncoder | None
    scaler: StandardScaler | RobustScaler | None


def load_split_indices(split_info_path: Path = SPLIT_INFO_PATH) -> dict[str, list[int]]:
    split_info = json.loads(split_info_path.read_text(encoding="utf-8"))
    return {name: indices for name, indices in split_info["indices"].items()}


def _clean_special_categories(df: pd.DataFrame, categorical_columns: list[str]) -> pd.DataFrame:
    result = df.copy()
    for column in categorical_columns:
        result[column] = result[column].astype("string")
        missing_mask = result[column].isna() | (result[column].str.upper() == "NULL")
        fill_value = SPECIAL_CATEGORY_FILL_VALUES.get(column, "Unknown")
        result[column] = result[column].mask(missing_mask, fill_value).astype(str)
    return result


def _fit_numeric_medians(df: pd.DataFrame, numeric_columns: list[str]) -> dict[str, float]:
    medians: dict[str, float] = {}
    for column in numeric_columns:
        if column == "children":
            medians[column] = 0.0
        else:
            medians[column] = float(df[column].median())
    return medians


def _fill_numeric(df: pd.DataFrame, numeric_medians: dict[str, float]) -> pd.DataFrame:
    result = df.copy()
    for column, median in numeric_medians.items():
        result[column] = result[column].fillna(median)
    return result


def _fit_outlier_bounds(
    df: pd.DataFrame,
    numeric_columns: list[str],
    strategy: OutlierStrategy,
) -> dict[str, dict[str, float]]:
    if strategy == "none":
        return {}

    quantiles = {
        "winsorize_1_99": (0.01, 0.99),
        "winsorize_0.5_99.5": (0.005, 0.995),
    }[strategy]
    lower_q, upper_q = quantiles

    bounds: dict[str, dict[str, float]] = {}
    for column in OUTLIER_COLUMNS:
        if column not in numeric_columns:
            continue
        bounds[column] = {
            "lower": float(df[column].quantile(lower_q)),
            "upper": float(df[column].quantile(upper_q)),
        }
    return bounds


def _apply_outlier_bounds(df: pd.DataFrame, bounds: dict[str, dict[str, float]]) -> pd.DataFrame:
    result = df.copy()
    for column, column_bounds in bounds.items():
        result[column] = result[column].clip(lower=column_bounds["lower"], upper=column_bounds["upper"])
    return result


def _fit_category_mappings(df: pd.DataFrame, categorical_columns: list[str]) -> dict[str, dict[str, int]]:
    mappings: dict[str, dict[str, int]] = {}
    for column in categorical_columns:
        values = sorted(df[column].astype(str).unique())
        mappings[column] = {value: index for index, value in enumerate(values)}
    return mappings


def _apply_label_encoding(df: pd.DataFrame, mappings: dict[str, dict[str, int]]) -> pd.DataFrame:
    result = df.copy()
    for column, mapping in mappings.items():
        result[column] = result[column].astype(str).map(mapping).fillna(-1).astype(int)
    return result


def _fit_frequency_maps(df: pd.DataFrame, columns: list[str]) -> dict[str, dict[str, float]]:
    frequencies: dict[str, dict[str, float]] = {}
    for column in columns:
        frequencies[column] = df[column].value_counts(normalize=True, dropna=False).to_dict()
    return frequencies


def _apply_frequency_encoding(df: pd.DataFrame, frequencies: dict[str, dict[str, float]]) -> pd.DataFrame:
    result = df.copy()
    for column, mapping in frequencies.items():
        result[f"{column}_frequency"] = result[column].map(mapping).fillna(0.0).astype(float)
        result = result.drop(columns=[column])
    return result


def _make_onehot_encoder() -> OneHotEncoder:
    try:
        return OneHotEncoder(handle_unknown="ignore", sparse_output=False)
    except TypeError:
        return OneHotEncoder(handle_unknown="ignore", sparse=False)


def _fit_scaler(
    df: pd.DataFrame,
    numeric_columns: list[str],
    strategy: ScalingStrategy,
) -> StandardScaler | RobustScaler | None:
    if strategy == "none" or not numeric_columns:
        return None
    scaler: StandardScaler | RobustScaler
    if strategy == "standard_scaler":
        scaler = StandardScaler()
    elif strategy == "robust_scaler":
        scaler = RobustScaler()
    else:
        raise ValueError(f"Unsupported scaling_strategy={strategy!r}")
    scaler.fit(df[numeric_columns])
    return scaler


def _apply_scaler(
    df: pd.DataFrame,
    numeric_columns: list[str],
    scaler: StandardScaler | RobustScaler | None,
) -> pd.DataFrame:
    if scaler is None or not numeric_columns:
        return df
    result = df.copy()
    result[numeric_columns] = scaler.transform(result[numeric_columns])
    return result


def _prepare_base_frame(df: pd.DataFrame, preprocessor: FittedPreprocessor) -> pd.DataFrame:
    base = df[preprocessor.feature_columns].copy()
    base = _clean_special_categories(base, preprocessor.categorical_columns)
    base = _fill_numeric(base, preprocessor.numeric_medians)
    base = _apply_outlier_bounds(base, preprocessor.outlier_bounds)
    return base


def fit_preprocessor(df: pd.DataFrame, train_indices: list[int], config: PreprocessingConfig) -> FittedPreprocessor:
    df = apply_feature_engineering(df, config.feature_config)
    feature_columns = get_feature_columns(list(df.columns), config.feature_mode)
    train_df = df.loc[train_indices, feature_columns].copy()

    forced_categorical_columns = [
        column for column in SPECIAL_CATEGORY_FILL_VALUES if column in feature_columns
    ]
    numeric_columns = [
        column
        for column in train_df.select_dtypes(include="number").columns.tolist()
        if column not in forced_categorical_columns
    ]
    categorical_columns = [column for column in feature_columns if column not in numeric_columns]
    train_df = _clean_special_categories(train_df, categorical_columns)

    numeric_medians = _fit_numeric_medians(train_df, numeric_columns)
    train_df = _fill_numeric(train_df, numeric_medians)
    outlier_bounds = _fit_outlier_bounds(train_df, numeric_columns, config.outlier_strategy)
    train_df = _apply_outlier_bounds(train_df, outlier_bounds)

    category_mappings: dict[str, dict[str, int]] = {}
    high_cardinality_frequencies: dict[str, dict[str, float]] = {}
    onehot_columns: list[str] = []
    onehot_encoder: OneHotEncoder | None = None

    if config.encoding_strategy == "label":
        category_mappings = _fit_category_mappings(train_df, categorical_columns)
        encoded_train = _apply_label_encoding(train_df, category_mappings)
    elif config.encoding_strategy == "onehot":
        high_cardinality_columns = [
            column for column in categorical_columns if column in config.high_cardinality_columns
        ]
        onehot_columns = [column for column in categorical_columns if column not in high_cardinality_columns]
        high_cardinality_frequencies = _fit_frequency_maps(train_df, high_cardinality_columns)
        encoded_train = _apply_frequency_encoding(train_df, high_cardinality_frequencies)
        if onehot_columns:
            onehot_encoder = _make_onehot_encoder()
            onehot_encoder.fit(encoded_train[onehot_columns])
            encoded_train = encoded_train.drop(columns=onehot_columns)
    elif config.encoding_strategy == "catboost":
        encoded_train = train_df.copy()
    else:
        raise ValueError(f"Unsupported encoding_strategy={config.encoding_strategy!r}")

    scaler_numeric_columns = [column for column in numeric_columns if column in encoded_train.columns]
    scaler = _fit_scaler(encoded_train, scaler_numeric_columns, config.scaling_strategy)

    return FittedPreprocessor(
        config=config,
        feature_columns=feature_columns,
        numeric_columns=numeric_columns,
        categorical_columns=categorical_columns,
        numeric_medians=numeric_medians,
        outlier_bounds=outlier_bounds,
        category_mappings=category_mappings,
        high_cardinality_frequencies=high_cardinality_frequencies,
        onehot_columns=onehot_columns,
        onehot_encoder=onehot_encoder,
        scaler=scaler,
    )


def transform(df: pd.DataFrame, preprocessor: FittedPreprocessor) -> pd.DataFrame:
    df = apply_feature_engineering(df, preprocessor.config.feature_config)
    result = _prepare_base_frame(df, preprocessor)

    if preprocessor.config.encoding_strategy == "label":
        result = _apply_label_encoding(result, preprocessor.category_mappings)
    elif preprocessor.config.encoding_strategy == "onehot":
        result = _apply_frequency_encoding(result, preprocessor.high_cardinality_frequencies)
        if preprocessor.onehot_columns and preprocessor.onehot_encoder is not None:
            encoded = preprocessor.onehot_encoder.transform(result[preprocessor.onehot_columns])
            encoded_columns = preprocessor.onehot_encoder.get_feature_names_out(preprocessor.onehot_columns)
            encoded_df = pd.DataFrame(encoded, columns=encoded_columns, index=result.index)
            result = pd.concat([result.drop(columns=preprocessor.onehot_columns), encoded_df], axis=1)
    elif preprocessor.config.encoding_strategy == "catboost":
        pass
    else:
        raise ValueError(f"Unsupported encoding_strategy={preprocessor.config.encoding_strategy!r}")

    scaler_numeric_columns = [column for column in preprocessor.numeric_columns if column in result.columns]
    result = _apply_scaler(result, scaler_numeric_columns, preprocessor.scaler)
    return result


def build_outlier_report(
    original_df: pd.DataFrame,
    train_indices: list[int],
    preprocessor: FittedPreprocessor,
) -> str:
    original_df = apply_feature_engineering(original_df, preprocessor.config.feature_config)
    train_df = original_df.loc[train_indices, preprocessor.feature_columns].copy()
    train_df = _clean_special_categories(train_df, preprocessor.categorical_columns)
    train_df = _fill_numeric(train_df, preprocessor.numeric_medians)

    lines = [
        "# 异常值处理报告",
        "",
        f"- 异常值策略：`{preprocessor.config.outlier_strategy}`",
        "- 边界仅基于训练集计算",
        "- 重复行策略：保留重复行，保持原始数据分布",
        "",
        "| column | lower | upper | clipped_count | clipped_rate | low_examples | high_examples |",
        "| --- | --- | --- | --- | --- | --- | --- |",
    ]

    if not preprocessor.outlier_bounds:
        lines.append("| 无 |  |  | 0 | 0 |  |  |")
        return "\n".join(lines) + "\n"

    for column, bounds in preprocessor.outlier_bounds.items():
        series = train_df[column]
        low_mask = series < bounds["lower"]
        high_mask = series > bounds["upper"]
        clipped_count = int((low_mask | high_mask).sum())
        clipped_rate = clipped_count / len(series)
        low_examples = ", ".join(str(value) for value in sorted(series[low_mask].unique())[:5])
        high_examples = ", ".join(str(value) for value in sorted(series[high_mask].unique(), reverse=True)[:5])
        lines.append(
            "| "
            + " | ".join(
                [
                    column,
                    f"{bounds['lower']:.6g}",
                    f"{bounds['upper']:.6g}",
                    str(clipped_count),
                    f"{clipped_rate:.6f}",
                    low_examples,
                    high_examples,
                ]
            )
            + " |"
        )

    return "\n".join(lines) + "\n"


def run_preprocessing(
    input_path: Path = RAW_DATA_PATH,
    split_info_path: Path = SPLIT_INFO_PATH,
    output_path: Path = PREPROCESSOR_PATH,
    report_path: Path = REPORTS_DIR / "outlier_report.md",
    config: PreprocessingConfig | None = None,
) -> tuple[Path, Path]:
    if config is None:
        config = PreprocessingConfig()

    df = pd.read_csv(input_path)
    engineered_df = apply_feature_engineering(df, config.feature_config)
    split_indices = load_split_indices(split_info_path)
    preprocessor = fit_preprocessor(df, split_indices["train"], config)

    transformed_shapes = {
        name: transform(df.loc[indices], preprocessor).shape for name, indices in split_indices.items()
    }
    report = build_outlier_report(df, split_indices["train"], preprocessor)
    feature_metadata_path = write_feature_metadata(engineered_df, config.feature_config, FEATURE_INFO_PATH)

    output_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(preprocessor, output_path)
    report_path.write_text(report, encoding="utf-8")

    metadata_path = METRICS_DIR / "preprocessing_info.json"
    metadata = {
        "config": asdict(preprocessor.config),
        "feature_version": preprocessor.config.feature_config.version,
        "created_feature_columns": engineered_df.attrs.get("created_feature_columns", []),
        "feature_count": len(preprocessor.feature_columns),
        "numeric_columns": preprocessor.numeric_columns,
        "categorical_columns": preprocessor.categorical_columns,
        "transformed_shapes": {name: list(shape) for name, shape in transformed_shapes.items()},
        "fit_partition": "train",
        "preprocessing_fit_before_split": False,
    }
    metadata_path.write_text(json.dumps(metadata, indent=2, ensure_ascii=False), encoding="utf-8")

    print(f"preprocessor: {output_path}")
    print(f"outlier_report: {report_path}")
    print(f"feature_metadata: {feature_metadata_path}")
    print(f"metadata: {metadata_path}")
    for name, shape in transformed_shapes.items():
        print(f"{name}: shape={shape}")
    return output_path, report_path


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Fit preprocessing artifacts using the train split only.")
    parser.add_argument("--input", type=Path, default=RAW_DATA_PATH, help="Input CSV path.")
    parser.add_argument("--split-info", type=Path, default=SPLIT_INFO_PATH, help="Split info JSON path.")
    parser.add_argument("--output", type=Path, default=PREPROCESSOR_PATH, help="Output preprocessor path.")
    parser.add_argument(
        "--report",
        type=Path,
        default=REPORTS_DIR / "outlier_report.md",
        help="Output outlier report path.",
    )
    parser.add_argument("--feature-mode", default="strict_features", help="Feature mode.")
    parser.add_argument("--encoding", default="onehot", choices=["onehot", "label", "catboost"], help="Encoding.")
    parser.add_argument(
        "--outliers",
        default="winsorize_1_99",
        choices=["none", "winsorize_1_99", "winsorize_0.5_99.5"],
        help="Outlier strategy.",
    )
    parser.add_argument(
        "--scaling",
        default="none",
        choices=["none", "standard_scaler", "robust_scaler"],
        help="Scaling strategy.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    config = PreprocessingConfig(
        feature_mode=args.feature_mode,
        encoding_strategy=args.encoding,
        outlier_strategy=args.outliers,
        scaling_strategy=args.scaling,
    )
    run_preprocessing(args.input, args.split_info, args.output, args.report, config)


if __name__ == "__main__":
    main()
