# 系统调参报告

## 调参设置

- 调参工具：Optuna
- 优化目标：valid ROC-AUC
- 阈值策略：固定 0.5，本阶段不做阈值优化
- 切分、泄漏控制、特征集和评估函数保持与阶段 09 一致
- 搜索规模：CatBoost 和 LightGBM 为主，XGBoost 轻量对照

## 调参前后对比

| model | split | baseline ROC-AUC | tuned ROC-AUC | delta ROC-AUC | baseline F1 | tuned F1 | delta F1 | tuned Precision | tuned Recall | tuned PR-AUC |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| CatBoostClassifier | valid | 0.907503 | 0.909546 | 0.002043 | 0.724237 | 0.729795 | 0.005558 | 0.843771 | 0.642947 | 0.874047 |
| CatBoostClassifier | test | 0.856032 | 0.854246 | -0.001786 | 0.599780 | 0.605909 | 0.006129 | 0.746246 | 0.510000 | 0.753164 |
| LightGBM | valid | 0.895677 | 0.902980 | 0.007303 | 0.726824 | 0.720309 | -0.006515 | 0.837047 | 0.632147 | 0.868088 |
| LightGBM | test | 0.841225 | 0.844605 | 0.003379 | 0.608900 | 0.590429 | -0.018471 | 0.720789 | 0.500000 | 0.738327 |
| XGBoost | valid | 0.902814 | 0.901804 | -0.001010 | 0.726142 | 0.725176 | -0.000966 | 0.841535 | 0.637087 | 0.866182 |
| XGBoost | test | 0.846236 | 0.843019 | -0.003217 | 0.602850 | 0.605640 | 0.002790 | 0.730755 | 0.517105 | 0.738549 |

## 最佳参数摘要

### CatBoostClassifier

- best_value_valid_roc_auc：0.909546

- `iterations`: `600`
- `depth`: `6`
- `learning_rate`: `0.11637555888495177`
- `l2_leaf_reg`: `2.8222627744617443`
- `bagging_temperature`: `0.47105561253122885`
- `random_strength`: `1.7425424030748562`

### LightGBM

- best_value_valid_roc_auc：0.902980

- `n_estimators`: `700`
- `num_leaves`: `89`
- `max_depth`: `4`
- `learning_rate`: `0.06645853351249122`
- `min_child_samples`: `74`
- `feature_fraction`: `0.7506179676244242`
- `bagging_fraction`: `0.9839274845303507`
- `lambda_l1`: `2.3001382058685393e-07`
- `lambda_l2`: `4.978402645739655`

### XGBoost

- best_value_valid_roc_auc：0.901804

- `n_estimators`: `400`
- `max_depth`: `6`
- `learning_rate`: `0.0280346163498812`
- `min_child_weight`: `5.321220042517372`
- `subsample`: `0.8372982312159574`
- `colsample_bytree`: `0.9671398133773157`
- `reg_alpha`: `2.3222339114120295e-07`
- `reg_lambda`: `3.9031794802187466e-07`
