# Hotel Booking Cancellation Prediction

本项目基于 `data/raw/hotel_bookings.csv` 训练二分类模型，预测酒店订单是否会取消。

开发流程见 [development/00_master_plan.md](development/00_master_plan.md)。

## 泄漏控制

- 标签列为 `is_canceled`。
- `reservation_status` 和 `reservation_status_date` 属于明确泄漏列，禁止进入训练特征。
- `assigned_room_type` 和 `booking_changes` 属于谨慎列，在 `strict_features` 模式中删除，在 `extended_features` 模式中保留用于对照实验。
- 完全重复行保留，以保持原始数据分布。
