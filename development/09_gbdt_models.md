# 阶段 09：强模型训练

## 目标

训练并比较主力 GBDT 模型，形成强模型候选集。

## 主力模型

必须训练并比较：

- `CatBoostClassifier`
- `LightGBM`
- `XGBoost`

## 默认优先级

1. CatBoost
2. LightGBM
3. XGBoost

## 训练要求

- 统一使用同一数据切分
- 保存每个模型的最佳参数
- 保存验证集和测试集预测概率
- 保存模型文件到 `outputs/models/`

## 完成标准

- 三个强模型都完成训练和评估
- 每个模型的参数、指标、预测概率和模型文件已保存
- 指标可与 baseline 横向比较

