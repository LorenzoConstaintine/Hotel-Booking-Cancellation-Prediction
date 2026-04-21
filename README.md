# Hotel Booking Cancellation Prediction

本项目基于 `data/raw/hotel_bookings.csv` 训练二分类模型，预测酒店订单是否会取消。开发流程见 [development/00_master_plan.md](development/00_master_plan.md)。

## 数据与标签

- 原始数据：`data/raw/hotel_bookings.csv`
- 标签列：`is_canceled`
- 任务类型：二分类
- 主指标：ROC-AUC
- 辅助指标：F1、Precision、Recall、PR-AUC、Accuracy

## 最终模型

- 最终主模型：`untuned CatBoost`
- 最终阈值：`0.26`
- 最终模型文件：`outputs/final/final_model.joblib`
- 最终说明文档：`outputs/final/final_model_card.md`
- 最终特征清单：`outputs/final/final_feature_list.csv`

最终测试集表现：

- ROC-AUC：0.856032
- PR-AUC：0.754812
- Precision：0.660394
- Recall：0.775789
- F1：0.713456
- Accuracy：0.768705

## 泄漏控制

- `reservation_status` 和 `reservation_status_date` 属于明确泄漏列，禁止进入训练特征。
- `assigned_room_type` 和 `booking_changes` 属于谨慎列，在 `strict_features` 模式中删除，在 `extended_features` 模式中保留用于对照实验。
- 完全重复行保留，以保持原始数据分布。

## 预处理与特征工程

- 时间切分：2015-2016 训练，2017 上半年验证，2017 下半年测试。
- 缺失值：`children` 缺失填 0；`agent`/`company` 缺失作为合法类别；其他类别缺失填 `Unknown`。
- 异常值：默认 `winsorize_1_99`。
- 编码：最终 CatBoost 模型使用原生类别特征。
- 特征版本：`features_v1`，包含住客数、总晚数、家庭/儿童、停车、特殊请求、时间派生和 `log1p` 特征。

## 训练方式

按阶段执行：

```bash
uv run python src/audit.py
uv run python src/leakage.py
uv run python src/split.py
uv run python src/preprocess.py
uv run python src/features.py
uv run python src/train_baseline.py
uv run python src/train_gbdt.py
uv run python src/tune.py
uv run python src/threshold.py
uv run python src/error_analysis.py
uv run python src/explain.py
uv run python src/finalize.py
```

## 推理方式

```bash
uv run python src/inference.py \
  --input data/raw/hotel_bookings.csv \
  --model outputs/final/final_model.joblib \
  --output outputs/final/final_predictions.csv
```

输出字段：

- `row_index`
- `prediction_probability`
- `prediction_label`
- `threshold`
- `model_name`
- `true_label`，当输入文件中存在 `is_canceled` 时输出

## 已知局限

- `country` 和 `agent` 是高基数字段，并且在模型解释中排名靠前，存在分布漂移和新类别冷启动风险。
- 当前最终模型基于历史时间切分验证，外推到新业务周期前需要重新检查数据分布。
- 阈值 `0.26` 针对当前验证集最大 F1 选择，不同业务成本下可能需要重新选择阈值。
- 本项目保留完全重复行以保持原始分布，因此结果反映的是当前数据集分布假设。
