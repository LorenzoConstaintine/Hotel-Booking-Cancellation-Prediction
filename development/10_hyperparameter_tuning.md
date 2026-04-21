# 阶段 10：系统调参

## 目标

对强模型进行系统调参，优先使用自动化搜索，并记录完整过程。

## 调参方式

优先使用：

- `Optuna`

如果依赖不方便，则使用：

- `RandomizedSearchCV`

## 初始调参范围

### CatBoost

- `depth`
- `learning_rate`
- `l2_leaf_reg`
- `iterations`
- `bagging_temperature`
- `random_strength`

### LightGBM

- `num_leaves`
- `max_depth`
- `learning_rate`
- `min_child_samples`
- `feature_fraction`
- `bagging_fraction`
- `lambda_l1`
- `lambda_l2`

### XGBoost

- `max_depth`
- `learning_rate`
- `min_child_weight`
- `subsample`
- `colsample_bytree`
- `reg_alpha`
- `reg_lambda`

## 终止规则

- 若连续 N 轮无提升，则提前停止
- 保存完整调参历史

## 输出文件

- `outputs/metrics/tuning_history.csv`

## 完成标准

- 至少完成 1 轮系统调参
- 调参历史完整保存
- 最优参数已写入实验记录

