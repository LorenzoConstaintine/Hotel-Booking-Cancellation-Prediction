# 阶段 08：Baseline 模型

## 目标

建立最低可比较标准。不得跳过 baseline 直接训练强模型或调参。

## 必跑模型

按顺序运行以下模型：

1. `DummyClassifier`
2. `LogisticRegression`
3. `RandomForestClassifier`

## 指标要求

每个模型必须输出：

- valid/test ROC-AUC
- F1
- Precision
- Recall
- PR-AUC
- 混淆矩阵
- 训练时间
- 推理时间

## 输出文件

- `outputs/metrics/baseline_metrics.csv`
- `outputs/reports/baseline_report.md`

## 完成标准

- 三个 baseline 全部完成
- 指标和报告已输出
- 训练、验证、测试使用同一套切分

