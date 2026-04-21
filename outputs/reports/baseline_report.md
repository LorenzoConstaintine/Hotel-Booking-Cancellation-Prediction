# Baseline 模型报告

## 训练设置

- 数据切分：复用 `outputs/metrics/split_info.json` 的时间切分
- 特征版本：`features_v1`
- 重复行策略：保留重复行，保持原始数据分布
- 泄漏控制：`reservation_status`、`reservation_status_date` 不进入特征

## 模型文件

| model | path |
| --- | --- |
| DummyClassifier | `/Users/lorenzo/PycharmProject/MachineLearning/8/outputs/models/baseline_DummyClassifier.joblib` |
| LogisticRegression | `/Users/lorenzo/PycharmProject/MachineLearning/8/outputs/models/baseline_LogisticRegression.joblib` |
| RandomForestClassifier | `/Users/lorenzo/PycharmProject/MachineLearning/8/outputs/models/baseline_RandomForestClassifier.joblib` |

## 指标汇总

| model | split | ROC-AUC | F1 | Precision | Recall | PR-AUC | Accuracy | Confusion Matrix [tn, fp, fn, tp] | train_s | infer_s |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| DummyClassifier | valid | 0.500000 | 0.000000 | 0.000000 | 0.000000 | 0.392295 | 0.607705 | [18504, 0, 11945, 0] | 0.004 | 0.000 |
| DummyClassifier | test | 0.500000 | 0.000000 | 0.000000 | 0.000000 | 0.371166 | 0.628834 | [6438, 0, 3800, 0] | 0.004 | 0.000 |
| LogisticRegression | valid | 0.881750 | 0.742449 | 0.720738 | 0.765509 | 0.845241 | 0.791652 | [14961, 3543, 2801, 9144] | 0.526 | 0.003 |
| LogisticRegression | test | 0.804672 | 0.649326 | 0.585216 | 0.729211 | 0.696789 | 0.707658 | [4474, 1964, 1029, 2771] | 0.526 | 0.001 |
| RandomForestClassifier | valid | 0.874621 | 0.699726 | 0.840197 | 0.599498 | 0.841669 | 0.798154 | [17142, 1362, 4784, 7161] | 1.946 | 0.079 |
| RandomForestClassifier | test | 0.809842 | 0.573558 | 0.746206 | 0.465789 | 0.707398 | 0.742919 | [5836, 602, 2030, 1770] | 1.946 | 0.037 |
