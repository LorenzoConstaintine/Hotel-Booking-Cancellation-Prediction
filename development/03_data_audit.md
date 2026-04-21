# 阶段 03：数据审计

## 目标

数据审计必须作为第一个开发阶段执行。此阶段只做读取、检查和报告，不做训练。

## 加载数据

- 读取 `hotel_bookings.csv`
- 输出 shape、列名、dtypes、前 5 行
- 检查是否存在以下列：
  - `is_canceled`
  - `reservation_status`
  - `reservation_status_date`
  - `children`
  - `agent`
  - `company`
  - `country`
  - `arrival_date_year`
  - `arrival_date_month`
  - `lead_time`
  - `adr`

## 输出数据审计报告

生成 `outputs/reports/data_audit.md`，至少包含：

- 数据行数、列数
- 每列数据类型
- 每列缺失率
- 重复行数量
- 标签分布，即 `is_canceled` 的比例
- 数值列描述统计
- 类别列唯一值个数
- 高基数字段识别
- 明显异常值候选字段

## 明确高基数字段

优先检查：

- `country`
- `agent`
- `company`

若唯一值数量明显偏高，标记为 `high_cardinality = True`。

## 完成标准

- 已生成 `outputs/reports/data_audit.md`
- 报告中包含缺失率、重复行、标签分布、数值统计和类别唯一值统计
- 高基数字段已明确标记

