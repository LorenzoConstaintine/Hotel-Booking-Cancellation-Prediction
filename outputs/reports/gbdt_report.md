# 强模型训练报告

## 训练设置

- 数据切分：复用 `outputs/metrics/split_info.json` 的时间切分
- 特征版本：`features_v1`
- 重复行策略：保留重复行，保持原始数据分布
- 泄漏控制：`reservation_status`、`reservation_status_date` 不进入特征
- CatBoost 使用原生类别特征；LightGBM 和 XGBoost 使用 label encoding 对照。

## 模型文件

| model | path |
| --- | --- |
| CatBoostClassifier | `/Users/lorenzo/PycharmProject/MachineLearning/8/outputs/models/gbdt_CatBoostClassifier.joblib` |
| LightGBM | `/Users/lorenzo/PycharmProject/MachineLearning/8/outputs/models/gbdt_LightGBM.joblib` |
| XGBoost | `/Users/lorenzo/PycharmProject/MachineLearning/8/outputs/models/gbdt_XGBoost.joblib` |

## 指标汇总

| model | split | ROC-AUC | F1 | Precision | Recall | PR-AUC | Accuracy | Confusion Matrix [tn, fp, fn, tp] | train_s | infer_s |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| CatBoostClassifier | valid | 0.907503 | 0.724237 | 0.845037 | 0.633654 | 0.872338 | 0.810700 | [17116, 1388, 4376, 7569] | 17.425 | 0.038 |
| CatBoostClassifier | test | 0.856032 | 0.599780 | 0.743480 | 0.502632 | 0.754812 | 0.751026 | [5779, 659, 1890, 1910] | 17.425 | 0.014 |
| LightGBM | valid | 0.895677 | 0.726824 | 0.838717 | 0.641272 | 0.863252 | 0.810897 | [17031, 1473, 4285, 7660] | 2.906 | 0.092 |
| LightGBM | test | 0.841225 | 0.608900 | 0.752517 | 0.511316 | 0.737875 | 0.756202 | [5799, 639, 1857, 1943] | 2.906 | 0.030 |
| XGBoost | valid | 0.902814 | 0.726142 | 0.838190 | 0.640519 | 0.868300 | 0.810470 | [17027, 1477, 4294, 7651] | 2.421 | 0.024 |
| XGBoost | test | 0.846236 | 0.602850 | 0.732681 | 0.512105 | 0.742626 | 0.749560 | [5728, 710, 1854, 1946] | 2.421 | 0.009 |
