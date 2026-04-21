# 模型解释报告

## 分析设置

- 主模型：`untuned CatBoost @ threshold=0.26`
- 对照模型：`tuned LightGBM @ threshold=0.23`
- 数据范围：测试集特征和现有模型文件
- 本阶段不重新训练模型
- CatBoost SHAP 基于测试集抽样最多 3000 行计算

## CatBoost 全局特征重要性 Top 20

| feature | importance |
| --- | --- |
| country | 18.696762 |
| agent | 17.467832 |
| required_car_parking_spaces | 12.254390 |
| deposit_type | 8.748205 |
| need_parking | 7.371510 |
| total_of_special_requests | 6.687984 |
| market_segment | 5.740967 |
| customer_type | 3.792762 |
| lead_time_log1p | 3.429879 |
| has_special_request | 2.852464 |
| lead_time | 2.797580 |
| distribution_channel | 1.378314 |
| arrival_month_number | 0.977944 |
| total_nights | 0.923979 |
| arrival_date_month | 0.747296 |
| adr_log1p | 0.736501 |
| stays_in_week_nights | 0.604669 |
| reserved_room_type | 0.525104 |
| previous_bookings_not_canceled | 0.522874 |
| adr | 0.474699 |

## CatBoost SHAP Top 20

| feature | mean_abs_shap | mean_shap |
| --- | --- | --- |
| country | 0.968474 | -0.354141 |
| agent | 0.618651 | -0.085918 |
| total_of_special_requests | 0.581311 | -0.206689 |
| deposit_type | 0.409933 | -0.306995 |
| customer_type | 0.324288 | 0.118419 |
| required_car_parking_spaces | 0.275608 | 0.030100 |
| has_special_request | 0.263638 | -0.105857 |
| arrival_date_year | 0.253751 | 0.250090 |
| lead_time_log1p | 0.196651 | 0.074395 |
| market_segment | 0.182874 | 0.075613 |
| previous_cancellations | 0.169113 | -0.150132 |
| need_parking | 0.142879 | 0.008794 |
| lead_time | 0.125699 | 0.051862 |
| previous_cancellations_log1p | 0.089608 | -0.079108 |
| arrival_month_number | 0.081028 | -0.010656 |
| arrival_date_month | 0.064695 | -0.030217 |
| distribution_channel | 0.060908 | 0.003712 |
| adr_log1p | 0.048289 | 0.032504 |
| arrival_date_week_number | 0.042520 | -0.038977 |
| total_nights | 0.038131 | 0.016952 |

## CatBoost Top 10 特征解释

- `country`：平均绝对 SHAP=0.968474，平均 SHAP=-0.354141，整体压低取消概率。
- `agent`：平均绝对 SHAP=0.618651，平均 SHAP=-0.085918，整体压低取消概率。
- `total_of_special_requests`：平均绝对 SHAP=0.581311，平均 SHAP=-0.206689，整体压低取消概率。
- `deposit_type`：平均绝对 SHAP=0.409933，平均 SHAP=-0.306995，整体压低取消概率。
- `customer_type`：平均绝对 SHAP=0.324288，平均 SHAP=0.118419，整体推高取消概率。
- `required_car_parking_spaces`：平均绝对 SHAP=0.275608，平均 SHAP=0.030100，整体推高取消概率。
- `has_special_request`：平均绝对 SHAP=0.263638，平均 SHAP=-0.105857，整体压低取消概率。
- `arrival_date_year`：平均绝对 SHAP=0.253751，平均 SHAP=0.250090，整体推高取消概率。
- `lead_time_log1p`：平均绝对 SHAP=0.196651，平均 SHAP=0.074395，整体推高取消概率。
- `market_segment`：平均绝对 SHAP=0.182874，平均 SHAP=0.075613，整体推高取消概率。

## CatBoost Dependence 分析

- 已输出 dependence 图：`outputs/figures/catboost_dependence.png`
- 覆盖特征：`total_of_special_requests`, `required_car_parking_spaces`, `has_special_request`

## LightGBM 全局特征重要性 Top 20

| feature | importance_gain | importance_split |
| --- | --- | --- |
| deposit_type | 120229.587385 | 184 |
| country | 74819.106653 | 904 |
| agent | 42030.902837 | 847 |
| lead_time | 41849.183668 | 815 |
| previous_cancellations | 34319.816689 | 100 |
| total_of_special_requests | 33225.180367 | 226 |
| market_segment | 28702.208562 | 322 |
| required_car_parking_spaces | 22626.557200 | 90 |
| lead_time_log1p | 14595.464012 | 260 |
| customer_type | 14272.655954 | 298 |
| arrival_date_year | 11613.361886 | 220 |
| previous_cancellations_log1p | 9550.382065 | 27 |
| adr | 8896.456427 | 631 |
| previous_bookings_not_canceled | 6686.395285 | 100 |
| arrival_date_week_number | 6003.682335 | 495 |
| has_special_request | 5353.970300 | 34 |
| total_nights | 4188.530073 | 221 |
| adr_log1p | 2599.196579 | 189 |
| arrival_date_day_of_month | 2463.522502 | 408 |
| arrival_date_month | 2448.796107 | 179 |

## CatBoost 与 LightGBM 重要特征对比

- Top 20 交集：`country`, `agent`, `required_car_parking_spaces`, `deposit_type`, `total_of_special_requests`, `market_segment`, `customer_type`, `lead_time_log1p`, `has_special_request`, `lead_time`, `total_nights`, `arrival_date_month`, `adr_log1p`, `previous_bookings_not_canceled`, `adr`
- CatBoost Top 20 独有：`need_parking`, `distribution_channel`, `arrival_month_number`, `stays_in_week_nights`, `reserved_room_type`
- LightGBM Top 20 独有：`previous_cancellations`, `arrival_date_year`, `previous_cancellations_log1p`, `arrival_date_week_number`, `arrival_date_day_of_month`

| feature | catboost_rank | importance | lightgbm_rank | importance_gain | in_both_top20 |
| --- | --- | --- | --- | --- | --- |
| country | 1.000000 | 18.696762 | 2.000000 | 74819.106653 | True |
| agent | 2.000000 | 17.467832 | 3.000000 | 42030.902837 | True |
| required_car_parking_spaces | 3.000000 | 12.254390 | 8.000000 | 22626.557200 | True |
| deposit_type | 4.000000 | 8.748205 | 1.000000 | 120229.587385 | True |
| total_of_special_requests | 6.000000 | 6.687984 | 6.000000 | 33225.180367 | True |
| market_segment | 7.000000 | 5.740967 | 7.000000 | 28702.208562 | True |
| customer_type | 8.000000 | 3.792762 | 10.000000 | 14272.655954 | True |
| lead_time_log1p | 9.000000 | 3.429879 | 9.000000 | 14595.464012 | True |
| has_special_request | 10.000000 | 2.852464 | 16.000000 | 5353.970300 | True |
| lead_time | 11.000000 | 2.797580 | 4.000000 | 41849.183668 | True |
| total_nights | 14.000000 | 0.923979 | 17.000000 | 4188.530073 | True |
| arrival_date_month | 15.000000 | 0.747296 | 20.000000 | 2448.796107 | True |
| adr_log1p | 16.000000 | 0.736501 | 18.000000 | 2599.196579 | True |
| previous_bookings_not_canceled | 19.000000 | 0.522874 | 14.000000 | 6686.395285 | True |
| adr | 20.000000 | 0.474699 | 13.000000 | 8896.456427 | True |
| need_parking | 5.000000 | 7.371510 |  |  | False |
| distribution_channel | 12.000000 | 1.378314 |  |  | False |
| arrival_month_number | 13.000000 | 0.977944 |  |  | False |
| stays_in_week_nights | 17.000000 | 0.604669 |  |  | False |
| reserved_room_type | 18.000000 | 0.525104 |  |  | False |
| previous_cancellations |  |  | 5.000000 | 34319.816689 | False |
| arrival_date_year |  |  | 11.000000 | 11613.361886 | False |
| previous_cancellations_log1p |  |  | 12.000000 | 9550.382065 | False |
| arrival_date_week_number |  |  | 15.000000 | 6003.682335 | False |
| arrival_date_day_of_month |  |  | 19.000000 | 2463.522502 | False |

## 结合 FP/FN 的解释

以下表格基于阶段 12 的高置信 FP/FN 样本，观察 CatBoost Top 10 SHAP 特征在错误样本中的分布。

| feature | error_type | sample_size | error_mean | error_median | non_error_mean | top_error_values |
| --- | --- | --- | --- | --- | --- | --- |
| country | FP | 20 |  |  |  | ITA:5, BRA:4, PRT:3, CHN:2, QAT:1 |
| country | FN | 20 |  |  |  | GBR:4, CHE:3, FRA:3, PRT:3, ESP:2 |
| agent | FP | 20 |  |  |  | 9.0:17, 240.0:2, 7.0:1 |
| agent | FN | 20 |  |  |  | NoAgent:5, 9.0:5, 240.0:4, 250.0:2, 242.0:1 |
| total_of_special_requests | FP | 20 | 0.000000 | 0.000000 | 0.863280 |  |
| total_of_special_requests | FN | 20 | 1.650000 | 2.000000 | 0.860051 |  |
| deposit_type | FP | 20 |  |  |  | No Deposit:20 |
| deposit_type | FN | 20 |  |  |  | No Deposit:20 |
| customer_type | FP | 20 |  |  |  | Transient:20 |
| customer_type | FN | 20 |  |  |  | Transient:15, Transient-Party:4, Contract:1 |
| required_car_parking_spaces | FP | 20 | 0.000000 | 0.000000 | 0.056567 |  |
| required_car_parking_spaces | FN | 20 | 0.000000 | 0.000000 | 0.056567 |  |
| has_special_request | FP | 20 | 0.000000 | 0.000000 | 0.592777 |  |
| has_special_request | FN | 20 | 0.950000 | 1.000000 | 0.590918 |  |
| arrival_date_year | FP | 20 | 2017.000000 | 2017.000000 | 2017.000000 |  |
| arrival_date_year | FN | 20 | 2017.000000 | 2017.000000 | 2017.000000 |  |
| lead_time_log1p | FP | 20 | 4.897455 | 5.070149 | 4.386279 |  |
| lead_time_log1p | FN | 20 | 3.032286 | 3.321895 | 4.389929 |  |
| market_segment | FP | 20 |  |  |  | Online TA:20 |
| market_segment | FN | 20 |  |  |  | Online TA:14, Direct:3, Offline TA/TO:1, Corporate:1, Complementary:1 |

## 高基数字段依赖风险

- 风险提示：高基数字段进入重要特征 Top 20。CatBoost：`country`, `agent`；LightGBM：`country`, `agent`。
- 本阶段不重训模型；后续若部署，应重点评估这些字段的稳定性、冷启动类别和地区/代理分布漂移。

## 结论

- 主模型存在一定高基数字段依赖风险，需要在最终定稿前保留风险说明。
- CatBoost 与 LightGBM 的重要特征存在部分交集，但排序差异明显，说明模型在若干业务维度上的依赖不完全一致。
- 结合阶段 12 的 FP/FN，误报和漏报更可能集中在提前期、渠道/市场、客户类型、押金类型和国家地区等特征组合上。
- 当前未发现足以推翻 `untuned CatBoost` 主候选地位的明显不稳定或可疑特征依赖；建议下一阶段继续以其作为最终定稿主模型。
