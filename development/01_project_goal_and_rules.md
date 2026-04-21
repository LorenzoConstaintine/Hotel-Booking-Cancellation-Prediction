# 阶段 01：项目目标与固定原则

## 项目目标

基于 `hotel_bookings.csv` 训练一个尽可能强、可复现、可解释的二分类模型，预测目标列 `is_canceled`。

## 最终要求

- 产出一个可复现的训练与评估 pipeline
- 明确避免数据泄漏
- 输出 baseline、强模型、调参结果、最终最优模型
- 给出最终测试集指标、阈值优化结果、特征重要性与误差分析
- 所有实验过程可追踪

## 必须遵守

- 先定义目标变量，再做任何预处理
- 先切分数据，再 fit 任何依赖统计量的处理器
- 严禁把明显泄漏列用于建模
- 严禁先对全量数据做编码、标准化、目标编码，再切分训练测试
- 所有实验都要记录参数、特征版本和指标

## 当前任务默认设定

- 任务类型：二分类
- 标签列：`is_canceled`
- 主评估指标：`ROC-AUC`
- 辅助指标：`F1`、`Precision`、`Recall`、`PR-AUC`、`Accuracy`
- 默认优先模型：`CatBoost`、`LightGBM`、`XGBoost`
- Baseline 模型：`DummyClassifier`、`LogisticRegression`、`RandomForest`

## 禁止事项

- 禁止把 `reservation_status` 或 `reservation_status_date` 放进训练特征
- 禁止先全量 fit 编码器或缩放器再切分
- 禁止仅凭 accuracy 判断模型优劣
- 禁止只报单一模型结果，不做 baseline
- 禁止不记录实验过程
- 禁止对高基数字段盲目 one-hot 而不做对照实验

