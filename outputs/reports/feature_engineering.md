# 特征工程报告

- 特征版本：`features_v1`
- 原始列数：32
- 特征工程后列数：48
- 新增特征数：16
- 旺季月份配置：7, 8

## 新增特征

| feature | description |
| --- | --- |
| total_guests | adults + children + babies |
| total_nights | stays_in_week_nights + stays_in_weekend_nights |
| has_children | children + babies > 0 |
| has_special_request | total_of_special_requests > 0 |
| need_parking | required_car_parking_spaces > 0 |
| is_family | children + babies > 0 |
| total_previous_history | previous_cancellations + previous_bookings_not_canceled |
| arrival_month_number | arrival_date_month mapped to month number |
| arrival_quarter | quarter derived from arrival month |
| arrival_season | season derived from arrival month |
| is_peak_season | arrival month in configured peak season months |
| lead_time_log1p | log1p transform clipped at zero before log |
| adr_log1p | log1p transform clipped at zero before log |
| days_in_waiting_list_log1p | log1p transform clipped at zero before log |
| previous_cancellations_log1p | log1p transform clipped at zero before log |
| previous_bookings_not_canceled_log1p | log1p transform clipped at zero before log |
