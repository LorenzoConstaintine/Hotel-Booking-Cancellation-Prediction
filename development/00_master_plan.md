# 开发总控目录

本目录用于追踪 Hotel Booking Cancellation Prediction 项目的完整开发流程。

每完成一个阶段后，将对应条目标记为 `[x]`。不得跳过前置阶段直接进入后续模型调参。

## 阶段清单

- [ ] [阶段 01：项目目标与固定原则](01_project_goal_and_rules.md)
- [x] [阶段 02：项目目录结构](02_project_structure.md)
- [x] [阶段 03：数据审计](03_data_audit.md)
- [x] [阶段 04：泄漏控制](04_leakage_control.md)
- [x] [阶段 05：数据切分](05_data_split.md)
- [x] [阶段 06：预处理方案](06_preprocessing.md)
- [x] [阶段 07：特征工程](07_feature_engineering.md)
- [x] [阶段 08：Baseline 模型](08_baseline_models.md)
- [x] [阶段 09：强模型训练](09_gbdt_models.md)
- [x] [阶段 10：系统调参](10_hyperparameter_tuning.md)
- [x] [阶段 11：阈值优化](11_threshold_optimization.md)
- [x] [阶段 12：误差分析](12_error_analysis.md)
- [x] [阶段 13：模型解释](13_model_explainability.md)
- [x] [阶段 14：最终定稿与推理接口](14_finalization_and_inference.md)
- [ ] [阶段 15：实验记录与验收标准](15_experiment_tracking_and_acceptance.md)

## 强制执行顺序

1. 数据审计
2. 泄漏控制
3. 数据切分
4. 基础预处理
5. Baseline
6. 特征工程
7. 强模型
8. 调参
9. 阈值优化
10. 误差分析
11. 模型解释
12. 最终定稿

不得跳过 1-5 直接调参。
