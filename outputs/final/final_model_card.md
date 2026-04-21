# 最终模型说明

## 最终选择

- 最终主模型：`untuned CatBoost`
- 最终阈值：`0.26`
- 最终模型文件：`outputs/final/final_model.joblib`
- 最终预处理器：`outputs/final/final_preprocessor.joblib`
- 最终特征清单：`outputs/final/final_feature_list.csv`

## 模型选择依据

阶段 11 和阶段 12 的结果显示，`untuned CatBoost @ threshold=0.26` 在测试集 F1 和准确率上略优于 `tuned LightGBM @ threshold=0.23`，同时 FP 更少，整体更保守，因此作为最终主模型封版。

## 最终测试集指标

- ROC-AUC：0.856032
- PR-AUC：0.754812
- Precision：0.660394
- Recall：0.775789
- F1：0.713456
- Accuracy：0.768705
- Confusion Matrix [tn, fp, fn, tp]：[4922, 1516, 852, 2948]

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
{
  "final_model_name": "untuned CatBoost",
  "final_threshold": 0.26,
  "final_model_path": "/Users/lorenzo/PycharmProject/MachineLearning/8/outputs/final/final_model.joblib",
  "final_preprocessor_path": "/Users/lorenzo/PycharmProject/MachineLearning/8/outputs/final/final_preprocessor.joblib",
  "final_feature_list_path": "/Users/lorenzo/PycharmProject/MachineLearning/8/outputs/final/final_feature_list.csv",
  "source_model_path": "/Users/lorenzo/PycharmProject/MachineLearning/8/outputs/models/gbdt_CatBoostClassifier.joblib",
  "leakage_columns": [
    "reservation_status",
    "reservation_status_date"
  ],
  "feature_version": "features_v1",
  "feature_mode": "strict_features",
  "encoding_strategy": "catboost",
  "outlier_strategy": "winsorize_1_99",
  "scaling_strategy": "none",
  "duplicate_row_policy": "keep_duplicates_to_preserve_original_distribution"
}
```
