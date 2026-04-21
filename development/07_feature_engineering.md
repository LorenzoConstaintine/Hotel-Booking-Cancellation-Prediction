# 阶段 07：特征工程

## 目标

在无泄漏前提下构造稳定、可解释的特征，并支持特征版本追踪。

## 基础构造

至少实现以下特征：

- `total_guests = adults + children + babies`
- `total_nights = stays_in_week_nights + stays_in_weekend_nights`
- `has_children = 1 if (children + babies) > 0 else 0`
- `has_special_request = 1 if total_of_special_requests > 0 else 0`
- `need_parking = 1 if required_car_parking_spaces > 0 else 0`
- `is_family = 1 if (children + babies) > 0 else 0`
- `total_previous_history = previous_cancellations + previous_bookings_not_canceled`

## 时间特征

如果存在以下列，则构造：

- `arrival_date_month`
- `arrival_date_week_number`
- `arrival_date_day_of_month`
- `arrival_date_year`

派生：

- `arrival_quarter`
- `arrival_season`
- `is_peak_season`，定义需配置化

## 偏态处理

对以下列尝试 `log1p` 版本并做实验对比：

- `lead_time`
- `adr`
- `days_in_waiting_list`
- `previous_cancellations`
- `previous_bookings_not_canceled`

## 完成标准

- 基础构造特征已实现
- 时间特征按可用列条件构造
- 偏态处理作为实验配置存在
- 特征版本已记录到实验日志

