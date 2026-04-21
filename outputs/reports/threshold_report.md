# 阈值优化报告

## 设置

- 候选模型：untuned CatBoost、tuned LightGBM
- 数据来源：现有 valid/test 预测概率，不重新训练模型
- 阈值范围：0.05 到 0.95，步长 0.01
- 阈值选择：仅基于验证集；测试集只用于对照评估
- 本阶段不改变模型参数，不做重新训练

## 推荐阈值

| candidate | type | split | threshold | Precision | Recall | F1 | Accuracy | Confusion Matrix [tn, fp, fn, tp] |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| tuned LightGBM | max_f1 | valid | 0.23 | 0.733509 | 0.813646 | 0.771502 | 0.810930 | [14973, 3531, 2226, 9719] |
| tuned LightGBM | max_f1 | test | 0.23 | 0.633416 | 0.807105 | 0.709789 | 0.755030 | [4663, 1775, 733, 3067] |
| tuned LightGBM | high_recall | valid | 0.23 | 0.733509 | 0.813646 | 0.771502 | 0.810930 | [14973, 3531, 2226, 9719] |
| tuned LightGBM | high_recall | test | 0.23 | 0.633416 | 0.807105 | 0.709789 | 0.755030 | [4663, 1775, 733, 3067] |
| tuned LightGBM | high_precision | valid | 0.35 | 0.800919 | 0.715362 | 0.755727 | 0.818582 | [16380, 2124, 3400, 8545] |
| tuned LightGBM | high_precision | test | 0.35 | 0.695008 | 0.604474 | 0.646587 | 0.754737 | [5430, 1008, 1503, 2297] |
| untuned CatBoost | max_f1 | valid | 0.26 | 0.760205 | 0.795144 | 0.777282 | 0.821242 | [15508, 2996, 2447, 9498] |
| untuned CatBoost | max_f1 | test | 0.26 | 0.660394 | 0.775789 | 0.713456 | 0.768705 | [4922, 1516, 852, 2948] |
| untuned CatBoost | high_recall | valid | 0.23 | 0.739374 | 0.818418 | 0.776890 | 0.815593 | [15058, 3446, 2169, 9776] |
| untuned CatBoost | high_recall | test | 0.23 | 0.638064 | 0.825789 | 0.719890 | 0.761477 | [4658, 1780, 662, 3138] |
| untuned CatBoost | high_precision | valid | 0.34 | 0.801748 | 0.737045 | 0.768036 | 0.825347 | [16327, 2177, 3141, 8804] |
| untuned CatBoost | high_precision | test | 0.34 | 0.700256 | 0.647368 | 0.672775 | 0.766263 | [5385, 1053, 1340, 2460] |

## 默认 0.5 与最大 F1 阈值对比

| candidate | split | selected threshold | default F1 | selected F1 | delta F1 | default Precision | selected Precision | default Recall | selected Recall |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| tuned LightGBM | valid | 0.23 | 0.720309 | 0.771502 | 0.051193 | 0.837047 | 0.733509 | 0.632147 | 0.813646 |
| tuned LightGBM | test | 0.23 | 0.590429 | 0.709789 | 0.119361 | 0.720789 | 0.633416 | 0.500000 | 0.807105 |
| untuned CatBoost | valid | 0.26 | 0.724237 | 0.777282 | 0.053045 | 0.845037 | 0.760205 | 0.633654 | 0.795144 |
| untuned CatBoost | test | 0.26 | 0.599780 | 0.713456 | 0.113676 | 0.743480 | 0.660394 | 0.502632 | 0.775789 |

## 当前最终模型候选排序建议

1. untuned CatBoost：验证集最大 F1 阈值 0.26，valid F1=0.777282，test F1=0.713456，test Precision=0.660394，test Recall=0.775789。
2. tuned LightGBM：验证集最大 F1 阈值 0.23，valid F1=0.771502，test F1=0.709789，test Precision=0.633416，test Recall=0.807105。

建议下一阶段误差分析前，将排序第一的模型作为主候选，排序第二的模型作为稳健性对照。
