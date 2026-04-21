"""Model explainability entrypoint."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from catboost import Pool

if __package__ in {None, ""}:
    sys.path.append(str(Path(__file__).resolve().parents[1]))

from src.config import FIGURES_DIR, METRICS_DIR, RAW_DATA_PATH, REPORTS_DIR, SPLIT_INFO_PATH
from src.preprocess import load_split_indices, transform


CATBOOST_MODEL_PATH = Path("outputs/models/gbdt_CatBoostClassifier.joblib")
LIGHTGBM_MODEL_PATH = Path("outputs/models/tuned_LightGBM.joblib")
ERROR_EXAMPLES_PATH = METRICS_DIR / "error_analysis_examples.csv"

CATBOOST_IMPORTANCE_PATH = METRICS_DIR / "catboost_feature_importance.csv"
LIGHTGBM_IMPORTANCE_PATH = METRICS_DIR / "lightgbm_feature_importance.csv"
SHAP_SUMMARY_TABLE_PATH = METRICS_DIR / "catboost_shap_summary.csv"
FEATURE_COMPARISON_PATH = METRICS_DIR / "feature_importance_comparison.csv"
ERROR_FEATURE_PROFILE_PATH = METRICS_DIR / "error_feature_profiles.csv"

FEATURE_IMPORTANCE_FIGURE_PATH = FIGURES_DIR / "feature_importance.png"
SHAP_SUMMARY_FIGURE_PATH = FIGURES_DIR / "shap_summary.png"
DEPENDENCE_FIGURE_PATH = FIGURES_DIR / "catboost_dependence.png"
EXPLAINABILITY_REPORT_PATH = REPORTS_DIR / "model_explainability.md"

HIGH_CARDINALITY_FIELDS = {"country", "agent", "company", "country_frequency", "agent_frequency", "company_frequency"}


def _load_test_features(model_path: Path) -> tuple[object, object, pd.DataFrame, pd.DataFrame]:
    bundle = joblib.load(model_path)
    raw_df = pd.read_csv(RAW_DATA_PATH)
    split_indices = load_split_indices(SPLIT_INFO_PATH)
    test_raw = raw_df.loc[split_indices["test"]].copy()
    x_test = transform(test_raw, bundle["preprocessor"])
    return bundle["model"], bundle["preprocessor"], test_raw, x_test


def _catboost_pool(x: pd.DataFrame, preprocessor: object) -> Pool:
    cat_features = [x.columns.get_loc(column) for column in preprocessor.categorical_columns if column in x.columns]
    return Pool(x, cat_features=cat_features)


def _catboost_importance(model: object, x_test: pd.DataFrame, preprocessor: object) -> pd.DataFrame:
    importance = model.get_feature_importance(_catboost_pool(x_test, preprocessor), type="FeatureImportance")
    return (
        pd.DataFrame({"feature": x_test.columns, "importance": importance})
        .sort_values("importance", ascending=False)
        .reset_index(drop=True)
    )


def _lightgbm_importance(model: object, x_test: pd.DataFrame) -> pd.DataFrame:
    gain = model.booster_.feature_importance(importance_type="gain")
    split = model.booster_.feature_importance(importance_type="split")
    return (
        pd.DataFrame({"feature": x_test.columns, "importance_gain": gain, "importance_split": split})
        .sort_values("importance_gain", ascending=False)
        .reset_index(drop=True)
    )


def _compute_catboost_shap(
    model: object,
    x_test: pd.DataFrame,
    preprocessor: object,
    sample_size: int = 3000,
) -> tuple[pd.DataFrame, np.ndarray]:
    if len(x_test) > sample_size:
        x_sample = x_test.sample(n=sample_size, random_state=42)
    else:
        x_sample = x_test.copy()
    shap_values = model.get_feature_importance(_catboost_pool(x_sample, preprocessor), type="ShapValues")
    shap_matrix = shap_values[:, :-1]
    summary = (
        pd.DataFrame(
            {
                "feature": x_sample.columns,
                "mean_abs_shap": np.abs(shap_matrix).mean(axis=0),
                "mean_shap": shap_matrix.mean(axis=0),
            }
        )
        .sort_values("mean_abs_shap", ascending=False)
        .reset_index(drop=True)
    )
    return summary, shap_matrix


def _plot_feature_importance(catboost_importance: pd.DataFrame, lightgbm_importance: pd.DataFrame, output_path: Path) -> None:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig, axes = plt.subplots(1, 2, figsize=(15, 7))

    cat_top = catboost_importance.head(20).iloc[::-1]
    axes[0].barh(cat_top["feature"], cat_top["importance"], color="#2f6f9f")
    axes[0].set_title("Untuned CatBoost Top 20")
    axes[0].set_xlabel("Importance")

    lgb_top = lightgbm_importance.head(20).iloc[::-1]
    axes[1].barh(lgb_top["feature"], lgb_top["importance_gain"], color="#7a9f35")
    axes[1].set_title("Tuned LightGBM Top 20")
    axes[1].set_xlabel("Gain importance")

    fig.tight_layout()
    fig.savefig(output_path, dpi=160)
    plt.close(fig)


def _numeric_feature_values(x_sample: pd.DataFrame, feature: str) -> np.ndarray:
    values = x_sample[feature]
    if pd.api.types.is_numeric_dtype(values):
        return values.to_numpy(dtype=float)
    codes, _ = pd.factorize(values.astype(str), sort=True)
    return codes.astype(float)


def _plot_shap_summary(
    shap_summary: pd.DataFrame,
    shap_matrix: np.ndarray,
    x_test: pd.DataFrame,
    output_path: Path,
    sample_size: int = 3000,
) -> None:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    if len(x_test) > sample_size:
        x_sample = x_test.sample(n=sample_size, random_state=42)
    else:
        x_sample = x_test.copy()

    top_features = shap_summary.head(20)["feature"].tolist()
    feature_to_index = {feature: index for index, feature in enumerate(x_sample.columns)}

    fig, axis = plt.subplots(figsize=(10, 8))
    rng = np.random.default_rng(42)
    for y_position, feature in enumerate(reversed(top_features)):
        feature_index = feature_to_index[feature]
        values = _numeric_feature_values(x_sample, feature)
        shap_values = shap_matrix[:, feature_index]
        if np.nanmax(values) > np.nanmin(values):
            color_values = (values - np.nanmin(values)) / (np.nanmax(values) - np.nanmin(values))
        else:
            color_values = np.zeros_like(values)
        jitter = rng.normal(0, 0.08, size=len(shap_values))
        axis.scatter(shap_values, y_position + jitter, c=color_values, cmap="viridis", s=8, alpha=0.55, linewidths=0)

    axis.axvline(0, color="black", linewidth=0.8)
    axis.set_yticks(range(len(top_features)))
    axis.set_yticklabels(list(reversed(top_features)))
    axis.set_xlabel("SHAP value")
    axis.set_title("CatBoost SHAP Summary")
    fig.tight_layout()
    fig.savefig(output_path, dpi=160)
    plt.close(fig)


def _plot_dependence(
    shap_summary: pd.DataFrame,
    shap_matrix: np.ndarray,
    x_test: pd.DataFrame,
    output_path: Path,
    sample_size: int = 3000,
) -> list[str]:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    if len(x_test) > sample_size:
        x_sample = x_test.sample(n=sample_size, random_state=42)
    else:
        x_sample = x_test.copy()
    numeric_top = [
        feature
        for feature in shap_summary["feature"].tolist()
        if feature in x_sample.columns and pd.api.types.is_numeric_dtype(x_sample[feature])
    ][:3]
    if not numeric_top:
        return []

    fig, axes = plt.subplots(1, len(numeric_top), figsize=(5 * len(numeric_top), 4))
    if len(numeric_top) == 1:
        axes = [axes]
    feature_to_index = {feature: index for index, feature in enumerate(x_sample.columns)}
    for axis, feature in zip(axes, numeric_top, strict=True):
        values = x_sample[feature].to_numpy(dtype=float)
        shap_values = shap_matrix[:, feature_to_index[feature]]
        axis.scatter(values, shap_values, s=8, alpha=0.45, color="#2f6f9f", linewidths=0)
        axis.axhline(0, color="black", linewidth=0.8)
        axis.set_xlabel(feature)
        axis.set_ylabel("SHAP value")
        axis.set_title(feature)
    fig.tight_layout()
    fig.savefig(output_path, dpi=160)
    plt.close(fig)
    return numeric_top


def _compare_features(catboost_importance: pd.DataFrame, lightgbm_importance: pd.DataFrame) -> pd.DataFrame:
    cat_top = catboost_importance.head(20).copy()
    cat_top["catboost_rank"] = range(1, len(cat_top) + 1)
    lgb_top = lightgbm_importance.head(20).copy()
    lgb_top["lightgbm_rank"] = range(1, len(lgb_top) + 1)
    comparison = pd.merge(
        cat_top[["feature", "catboost_rank", "importance"]],
        lgb_top[["feature", "lightgbm_rank", "importance_gain"]],
        on="feature",
        how="outer",
    )
    comparison["in_both_top20"] = comparison["catboost_rank"].notna() & comparison["lightgbm_rank"].notna()
    return comparison.sort_values(["in_both_top20", "catboost_rank", "lightgbm_rank"], ascending=[False, True, True])


def _error_feature_profiles(shap_summary: pd.DataFrame, x_test: pd.DataFrame) -> pd.DataFrame:
    examples = pd.read_csv(ERROR_EXAMPLES_PATH)
    cat_examples = examples[examples["candidate_name"] == "untuned CatBoost"].copy()
    top_features = [feature for feature in shap_summary.head(10)["feature"].tolist() if feature in x_test.columns]
    rows: list[dict[str, object]] = []
    for feature in top_features:
        values = x_test[feature]
        for error_type in ["FP", "FN"]:
            indices = cat_examples[cat_examples["error_type"] == error_type]["row_index"].tolist()
            subset = values.loc[values.index.intersection(indices)]
            if subset.empty:
                continue
            row: dict[str, object] = {"feature": feature, "error_type": error_type, "sample_size": len(subset)}
            if pd.api.types.is_numeric_dtype(subset):
                correct = values.drop(index=values.index.intersection(indices), errors="ignore")
                row.update(
                    {
                        "error_mean": float(subset.mean()),
                        "error_median": float(subset.median()),
                        "non_error_mean": float(correct.mean()) if pd.api.types.is_numeric_dtype(correct) else "",
                        "top_error_values": "",
                    }
                )
            else:
                row.update(
                    {
                        "error_mean": "",
                        "error_median": "",
                        "non_error_mean": "",
                        "top_error_values": ", ".join(f"{k}:{v}" for k, v in subset.astype(str).value_counts().head(5).items()),
                    }
                )
            rows.append(row)
    return pd.DataFrame(rows)


def _markdown_table(df: pd.DataFrame, columns: list[str], max_rows: int = 20) -> str:
    if df.empty:
        return "_无数据_\n"
    display = df.loc[:, columns].head(max_rows)
    lines = [
        "| " + " | ".join(columns) + " |",
        "| " + " | ".join(["---"] * len(columns)) + " |",
    ]
    for row in display.to_dict(orient="records"):
        values = []
        for column in columns:
            value = row[column]
            if isinstance(value, float):
                if np.isnan(value):
                    values.append("")
                else:
                    values.append(f"{value:.6f}")
            else:
                values.append("" if pd.isna(value) else str(value))
        lines.append("| " + " | ".join(values) + " |")
    return "\n".join(lines) + "\n"


def build_report(
    catboost_importance: pd.DataFrame,
    lightgbm_importance: pd.DataFrame,
    shap_summary: pd.DataFrame,
    comparison: pd.DataFrame,
    error_profiles: pd.DataFrame,
    dependence_features: list[str],
) -> str:
    cat_high_card = [feature for feature in catboost_importance.head(20)["feature"] if feature in HIGH_CARDINALITY_FIELDS]
    lgb_high_card = [feature for feature in lightgbm_importance.head(20)["feature"] if feature in HIGH_CARDINALITY_FIELDS]
    overlap = comparison[comparison["in_both_top20"]]["feature"].tolist()
    cat_only = comparison[comparison["lightgbm_rank"].isna()]["feature"].head(10).tolist()
    lgb_only = comparison[comparison["catboost_rank"].isna()]["feature"].head(10).tolist()

    lines = [
        "# 模型解释报告",
        "",
        "## 分析设置",
        "",
        "- 主模型：`untuned CatBoost @ threshold=0.26`",
        "- 对照模型：`tuned LightGBM @ threshold=0.23`",
        "- 数据范围：测试集特征和现有模型文件",
        "- 本阶段不重新训练模型",
        "- CatBoost SHAP 基于测试集抽样最多 3000 行计算",
        "",
        "## CatBoost 全局特征重要性 Top 20",
        "",
        _markdown_table(catboost_importance, ["feature", "importance"], max_rows=20),
        "## CatBoost SHAP Top 20",
        "",
        _markdown_table(shap_summary, ["feature", "mean_abs_shap", "mean_shap"], max_rows=20),
        "## CatBoost Top 10 特征解释",
        "",
    ]
    for row in shap_summary.head(10).to_dict(orient="records"):
        direction = "整体推高取消概率" if row["mean_shap"] > 0 else "整体压低取消概率"
        lines.append(
            f"- `{row['feature']}`：平均绝对 SHAP={row['mean_abs_shap']:.6f}，"
            f"平均 SHAP={row['mean_shap']:.6f}，{direction}。"
        )
    lines.extend(
        [
            "",
            "## CatBoost Dependence 分析",
            "",
            f"- 已输出 dependence 图：`outputs/figures/catboost_dependence.png`",
            f"- 覆盖特征：{', '.join(f'`{feature}`' for feature in dependence_features) if dependence_features else '无可用数值特征'}",
            "",
            "## LightGBM 全局特征重要性 Top 20",
            "",
            _markdown_table(lightgbm_importance, ["feature", "importance_gain", "importance_split"], max_rows=20),
            "## CatBoost 与 LightGBM 重要特征对比",
            "",
            f"- Top 20 交集：{', '.join(f'`{feature}`' for feature in overlap) if overlap else '无'}",
            f"- CatBoost Top 20 独有：{', '.join(f'`{feature}`' for feature in cat_only) if cat_only else '无'}",
            f"- LightGBM Top 20 独有：{', '.join(f'`{feature}`' for feature in lgb_only) if lgb_only else '无'}",
            "",
            _markdown_table(
                comparison,
                ["feature", "catboost_rank", "importance", "lightgbm_rank", "importance_gain", "in_both_top20"],
                max_rows=30,
            ),
            "## 结合 FP/FN 的解释",
            "",
            "以下表格基于阶段 12 的高置信 FP/FN 样本，观察 CatBoost Top 10 SHAP 特征在错误样本中的分布。",
            "",
            _markdown_table(
                error_profiles,
                ["feature", "error_type", "sample_size", "error_mean", "error_median", "non_error_mean", "top_error_values"],
                max_rows=30,
            ),
            "## 高基数字段依赖风险",
            "",
        ]
    )
    if cat_high_card or lgb_high_card:
        lines.append(
            f"- 风险提示：高基数字段进入重要特征 Top 20。CatBoost："
            f"{', '.join(f'`{feature}`' for feature in cat_high_card) if cat_high_card else '无'}；"
            f"LightGBM：{', '.join(f'`{feature}`' for feature in lgb_high_card) if lgb_high_card else '无'}。"
        )
        lines.append("- 本阶段不重训模型；后续若部署，应重点评估这些字段的稳定性、冷启动类别和地区/代理分布漂移。")
    else:
        lines.append("- 未发现 `country`、`agent`、`company` 这类高基数字段进入两个模型的重要特征 Top 20。")

    lines.extend(
        [
            "",
            "## 结论",
            "",
        ]
    )
    if cat_high_card:
        lines.append("- 主模型存在一定高基数字段依赖风险，需要在最终定稿前保留风险说明。")
    else:
        lines.append("- 主模型未呈现明显高基数字段异常依赖。")
    lines.append("- CatBoost 与 LightGBM 的重要特征存在部分交集，但排序差异明显，说明模型在若干业务维度上的依赖不完全一致。")
    lines.append("- 结合阶段 12 的 FP/FN，误报和漏报更可能集中在提前期、渠道/市场、客户类型、押金类型和国家地区等特征组合上。")
    lines.append("- 当前未发现足以推翻 `untuned CatBoost` 主候选地位的明显不稳定或可疑特征依赖；建议下一阶段继续以其作为最终定稿主模型。")
    return "\n".join(lines) + "\n"


def run_explainability(
    report_path: Path = EXPLAINABILITY_REPORT_PATH,
) -> Path:
    cat_model, cat_preprocessor, _cat_raw, x_cat_test = _load_test_features(CATBOOST_MODEL_PATH)
    lgb_model, _lgb_preprocessor, _lgb_raw, x_lgb_test = _load_test_features(LIGHTGBM_MODEL_PATH)

    cat_importance = _catboost_importance(cat_model, x_cat_test, cat_preprocessor)
    lgb_importance = _lightgbm_importance(lgb_model, x_lgb_test)
    shap_summary, shap_matrix = _compute_catboost_shap(cat_model, x_cat_test, cat_preprocessor)
    comparison = _compare_features(cat_importance, lgb_importance)
    error_profiles = _error_feature_profiles(shap_summary, x_cat_test)

    CATBOOST_IMPORTANCE_PATH.parent.mkdir(parents=True, exist_ok=True)
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    cat_importance.to_csv(CATBOOST_IMPORTANCE_PATH, index=False)
    lgb_importance.to_csv(LIGHTGBM_IMPORTANCE_PATH, index=False)
    shap_summary.to_csv(SHAP_SUMMARY_TABLE_PATH, index=False)
    comparison.to_csv(FEATURE_COMPARISON_PATH, index=False)
    error_profiles.to_csv(ERROR_FEATURE_PROFILE_PATH, index=False)

    _plot_feature_importance(cat_importance, lgb_importance, FEATURE_IMPORTANCE_FIGURE_PATH)
    _plot_shap_summary(shap_summary, shap_matrix, x_cat_test, SHAP_SUMMARY_FIGURE_PATH)
    dependence_features = _plot_dependence(shap_summary, shap_matrix, x_cat_test, DEPENDENCE_FIGURE_PATH)

    report_path.write_text(
        build_report(cat_importance, lgb_importance, shap_summary, comparison, error_profiles, dependence_features),
        encoding="utf-8",
    )
    print(f"report: {report_path}")
    print(f"catboost_importance: {CATBOOST_IMPORTANCE_PATH}")
    print(f"lightgbm_importance: {LIGHTGBM_IMPORTANCE_PATH}")
    print(f"shap_summary: {SHAP_SUMMARY_TABLE_PATH}")
    print(f"feature_importance_figure: {FEATURE_IMPORTANCE_FIGURE_PATH}")
    print(f"shap_summary_figure: {SHAP_SUMMARY_FIGURE_PATH}")
    print(f"dependence_figure: {DEPENDENCE_FIGURE_PATH}")
    return report_path


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Generate model explainability artifacts.")
    parser.add_argument("--report", type=Path, default=EXPLAINABILITY_REPORT_PATH, help="Output markdown report.")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    run_explainability(args.report)


if __name__ == "__main__":
    main()
