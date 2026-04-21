# 阶段 12：误差分析

## 目标

针对最佳模型分析错误类型，理解 FP 和 FN 的业务分布。

## 必做分析

针对最佳模型，分析：

- FP：预测取消但实际未取消
- FN：预测未取消但实际取消

## 分组分析

按以下维度切片统计表现：

- `hotel`，如果存在
- `arrival_date_month`
- `customer_type`
- `market_segment`
- `deposit_type`
- `lead_time` 分箱
- `total_nights` 分箱
- `country`，仅高频类别
- `is_repeated_guest`

## 输出文件

- `outputs/reports/error_analysis.md`

## 完成标准

- FP 和 FN 已分别分析
- 关键维度分组表现已输出
- 错误分析结论能支持最终模型选择

