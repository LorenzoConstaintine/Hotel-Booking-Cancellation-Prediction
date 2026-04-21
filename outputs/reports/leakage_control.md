# 泄漏控制报告

## 固定策略

- 标签列：`is_canceled`
- 必删泄漏列：`reservation_status`、`reservation_status_date`
- 谨慎列：`assigned_room_type`、`booking_changes`
- 重复行处理：保留重复行，保持原始数据分布

## 疑似泄漏列检查

| column | reason |
| --- | --- |
| is_canceled | target column |
| reservation_status | known leakage column |
| reservation_status_date | known leakage column |

## 特征模式

### strict_features

- 说明：Only booking-time or earlier information is retained.
- 特征数量：27
- 删除列：`is_canceled`, `assigned_room_type`, `booking_changes`, `reservation_status`, `reservation_status_date`

### extended_features

- 说明：Later pre-arrival information may be retained for comparison.
- 特征数量：29
- 删除列：`is_canceled`, `reservation_status`, `reservation_status_date`
