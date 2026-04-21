# 最终验收报告

- 生成时间：2026-04-21T22:29:33
- 项目完成状态：通过
- 本阶段未重新训练模型，未新增调参实验，未改变最终封版方案。

## 最终模型与阈值

- 最终模型：`untuned CatBoost`
- 最终阈值：`0.26`
- 最终模型文件：`outputs/final/final_model.joblib`

## 最终指标

- ROC-AUC：0.856032
- PR-AUC：0.754812
- Precision：0.660394
- Recall：0.775789
- F1：0.713456
- Accuracy：0.768705
- Confusion Matrix [tn, fp, fn, tp]：[4922, 1516, 852, 2948]

## 验收清单

| item | passed |
| --- | --- |
| 数据审计报告完成 | True |
| 泄漏字段已剔除并有说明 | True |
| 至少完成 3 个 baseline | True |
| 至少完成 3 个强模型对比 | True |
| 完成至少 1 轮系统调参 | True |
| 完成阈值优化 | True |
| 完成误差分析 | True |
| 完成模型解释 | True |
| 保存最终模型和预处理器 | True |
| 完成 README 和推理脚本 | True |
| 所有结果可复现 | True |

## 产物清单

| artifact | size_bytes | required |
| --- | --- | --- |
| acceptance_predictions.csv | 6197983 | False |
| catboost_feature_importance.csv | 1529 | True |
| catboost_shap_summary.csv | 2442 | True |
| final_artifact_inventory.csv | 1244 | False |
| final_feature_list.csv | 1265 | True |
| final_metrics.json | 430 | True |
| final_model.joblib | 2039565 | True |
| final_model_card.md | 2729 | True |
| final_model_manifest.json | 875 | True |
| final_predictions.csv | 6197983 | True |
| final_preprocessor.joblib | 2216 | True |
| threshold_recommendations.csv | 1780 | True |

## 一致性检查

| manifest_model_name | manifest_threshold | metrics_model_name | metrics_threshold | readme_consistent | model_card_consistent | manifest_metrics_consistent |
| --- | --- | --- | --- | --- | --- | --- |
| untuned CatBoost | 0.260000 | untuned CatBoost | 0.260000 | True | True | True |

## 依赖检查

| package | available | version |
| --- | --- | --- |
| pandas | True | 3.0.2 |
| sklearn | True | 1.8.0 |
| catboost | True | 1.2.10 |
| lightgbm | True | 4.6.0 |
| xgboost | True | 3.2.0 |
| optuna | True | 4.8.0 |
| joblib | True | 1.5.3 |
| matplotlib | True | 3.10.8 |

## 最小可复现性验证

- 推理命令：`uv run python src/inference.py --input /Users/lorenzo/PycharmProject/MachineLearning/8/data/raw/hotel_bookings.csv --model /Users/lorenzo/PycharmProject/MachineLearning/8/outputs/final/final_model.joblib --output /Users/lorenzo/PycharmProject/MachineLearning/8/outputs/final/acceptance_predictions.csv`
- 返回码：0
- 原始行数：119390
- 输出行数：119390
- 输出行数正确：True
- 输出字段正确：True

## 已知风险

- `country` 和 `agent` 是高基数字段，并且在模型解释中排名靠前，存在分布漂移和新类别冷启动风险。
- 阈值 `0.26` 以当前验证集最大 F1 为目标，业务成本变化时应重新评估阈值。
- 当前结果基于历史时间切分，外推到新周期前需要重新检查数据分布。

## 交付结论

- 是否满足交付条件：是
- `outputs/final/` 最终产物齐全。
