# 阶段 04：泄漏控制

## 目标

泄漏控制是最高优先级。任何训练、特征工程、编码或缩放之前，都必须明确目标列和不可用特征。

## 必删列

默认主方案中，直接删除以下列：

- `reservation_status`
- `reservation_status_date`

## 谨慎列

以下列保留与否要做成可配置项：

- `assigned_room_type`
- `booking_changes`

要求实现两种特征模式：

- `strict_features`：仅保留预订时或较早可获得的信息
- `extended_features`：允许使用更接近到店前的信息

两种模式都需要运行实验，并比较性能差异。

## 防泄漏检查函数

实现一个函数：

- 输入：候选特征列表
- 输出：疑似泄漏列列表

默认规则：

- 列名包含 `status`
- 列名明显表示最终结果、后验状态、结算信息
- 与标签高度直接重合

## 完成标准

- 必删列不会进入任何训练特征
- `strict_features` 和 `extended_features` 已配置化
- 防泄漏检查函数已实现
- 泄漏控制说明写入最终 README 或报告

