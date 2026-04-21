# 数据审计报告

## 基本信息

- 数据文件：`/Users/lorenzo/PycharmProject/MachineLearning/8/data/raw/hotel_bookings.csv`
- 行数：119390
- 列数：32
- 重复行数量：31994
- 重复行处理决策：保留重复行，保持原始数据分布

## 关键列检查

- 已存在关键列：is_canceled, reservation_status, reservation_status_date, children, agent, company, country, arrival_date_year, arrival_date_month, lead_time, adr
- 缺失关键列：无

## 前 5 行

| hotel | is_canceled | lead_time | arrival_date_year | arrival_date_month | arrival_date_week_number | arrival_date_day_of_month | stays_in_weekend_nights | stays_in_week_nights | adults | children | babies | meal | country | market_segment | distribution_channel | is_repeated_guest | previous_cancellations | previous_bookings_not_canceled | reserved_room_type | assigned_room_type | booking_changes | deposit_type | agent | company | days_in_waiting_list | customer_type | adr | required_car_parking_spaces | total_of_special_requests | reservation_status | reservation_status_date |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Resort Hotel | 0 | 342 | 2015 | July | 27 | 1 | 0 | 0 | 2 | 0 | 0 | BB | PRT | Direct | Direct | 0 | 0 | 0 | C | C | 3 | No Deposit |  |  | 0 | Transient | 0 | 0 | 0 | Check-Out | 2015-07-01 |
| Resort Hotel | 0 | 737 | 2015 | July | 27 | 1 | 0 | 0 | 2 | 0 | 0 | BB | PRT | Direct | Direct | 0 | 0 | 0 | C | C | 4 | No Deposit |  |  | 0 | Transient | 0 | 0 | 0 | Check-Out | 2015-07-01 |
| Resort Hotel | 0 | 7 | 2015 | July | 27 | 1 | 0 | 1 | 1 | 0 | 0 | BB | GBR | Direct | Direct | 0 | 0 | 0 | A | C | 0 | No Deposit |  |  | 0 | Transient | 75 | 0 | 0 | Check-Out | 2015-07-02 |
| Resort Hotel | 0 | 13 | 2015 | July | 27 | 1 | 0 | 1 | 1 | 0 | 0 | BB | GBR | Corporate | Corporate | 0 | 0 | 0 | A | A | 0 | No Deposit | 304 |  | 0 | Transient | 75 | 0 | 0 | Check-Out | 2015-07-02 |
| Resort Hotel | 0 | 14 | 2015 | July | 27 | 1 | 0 | 2 | 2 | 0 | 0 | BB | GBR | Online TA | TA/TO | 0 | 0 | 0 | A | A | 0 | No Deposit | 240 |  | 0 | Transient | 98 | 0 | 1 | Check-Out | 2015-07-03 |

## 每列数据类型

| column | dtype |
| --- | --- |
| hotel | str |
| is_canceled | int64 |
| lead_time | int64 |
| arrival_date_year | int64 |
| arrival_date_month | str |
| arrival_date_week_number | int64 |
| arrival_date_day_of_month | int64 |
| stays_in_weekend_nights | int64 |
| stays_in_week_nights | int64 |
| adults | int64 |
| children | float64 |
| babies | int64 |
| meal | str |
| country | str |
| market_segment | str |
| distribution_channel | str |
| is_repeated_guest | int64 |
| previous_cancellations | int64 |
| previous_bookings_not_canceled | int64 |
| reserved_room_type | str |
| assigned_room_type | str |
| booking_changes | int64 |
| deposit_type | str |
| agent | float64 |
| company | float64 |
| days_in_waiting_list | int64 |
| customer_type | str |
| adr | float64 |
| required_car_parking_spaces | int64 |
| total_of_special_requests | int64 |
| reservation_status | str |
| reservation_status_date | str |

## 每列缺失率

| column | missing_count | missing_rate |
| --- | --- | --- |
| hotel | 0 | 0 |
| is_canceled | 0 | 0 |
| lead_time | 0 | 0 |
| arrival_date_year | 0 | 0 |
| arrival_date_month | 0 | 0 |
| arrival_date_week_number | 0 | 0 |
| arrival_date_day_of_month | 0 | 0 |
| stays_in_weekend_nights | 0 | 0 |
| stays_in_week_nights | 0 | 0 |
| adults | 0 | 0 |
| children | 4 | 3.4e-05 |
| babies | 0 | 0 |
| meal | 0 | 0 |
| country | 488 | 0.004087 |
| market_segment | 0 | 0 |
| distribution_channel | 0 | 0 |
| is_repeated_guest | 0 | 0 |
| previous_cancellations | 0 | 0 |
| previous_bookings_not_canceled | 0 | 0 |
| reserved_room_type | 0 | 0 |
| assigned_room_type | 0 | 0 |
| booking_changes | 0 | 0 |
| deposit_type | 0 | 0 |
| agent | 16340 | 0.136862 |
| company | 112593 | 0.943069 |
| days_in_waiting_list | 0 | 0 |
| customer_type | 0 | 0 |
| adr | 0 | 0 |
| required_car_parking_spaces | 0 | 0 |
| total_of_special_requests | 0 | 0 |
| reservation_status | 0 | 0 |
| reservation_status_date | 0 | 0 |

## 标签分布

| label | count | rate |
| --- | --- | --- |
| 0 | 75166 | 0.629584 |
| 1 | 44224 | 0.370416 |

## 数值列描述统计

| column | count | mean | std | min | 25% | 50% | 75% | max |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| is_canceled | 119390 | 0.370416 | 0.482918 | 0 | 0 | 0 | 1 | 1 |
| lead_time | 119390 | 104.011 | 106.863 | 0 | 18 | 69 | 160 | 737 |
| arrival_date_year | 119390 | 2016.16 | 0.707476 | 2015 | 2016 | 2016 | 2017 | 2017 |
| arrival_date_week_number | 119390 | 27.1652 | 13.6051 | 1 | 16 | 28 | 38 | 53 |
| arrival_date_day_of_month | 119390 | 15.7982 | 8.78083 | 1 | 8 | 16 | 23 | 31 |
| stays_in_weekend_nights | 119390 | 0.927599 | 0.998613 | 0 | 0 | 1 | 2 | 19 |
| stays_in_week_nights | 119390 | 2.5003 | 1.90829 | 0 | 1 | 2 | 3 | 50 |
| adults | 119390 | 1.8564 | 0.579261 | 0 | 2 | 2 | 2 | 55 |
| children | 119386 | 0.10389 | 0.398561 | 0 | 0 | 0 | 0 | 10 |
| babies | 119390 | 0.00794874 | 0.0974362 | 0 | 0 | 0 | 0 | 10 |
| is_repeated_guest | 119390 | 0.0319122 | 0.175767 | 0 | 0 | 0 | 0 | 1 |
| previous_cancellations | 119390 | 0.0871178 | 0.844336 | 0 | 0 | 0 | 0 | 26 |
| previous_bookings_not_canceled | 119390 | 0.137097 | 1.49744 | 0 | 0 | 0 | 0 | 72 |
| booking_changes | 119390 | 0.221124 | 0.652306 | 0 | 0 | 0 | 0 | 21 |
| agent | 103050 | 86.6934 | 110.775 | 1 | 9 | 14 | 229 | 535 |
| company | 6797 | 189.267 | 131.655 | 6 | 62 | 179 | 270 | 543 |
| days_in_waiting_list | 119390 | 2.32115 | 17.5947 | 0 | 0 | 0 | 0 | 391 |
| adr | 119390 | 101.831 | 50.5358 | -6.38 | 69.29 | 94.575 | 126 | 5400 |
| required_car_parking_spaces | 119390 | 0.0625178 | 0.245291 | 0 | 0 | 0 | 0 | 8 |
| total_of_special_requests | 119390 | 0.571363 | 0.792798 | 0 | 0 | 0 | 1 | 5 |

## 类别列唯一值个数

| column | unique_count | unique_rate |
| --- | --- | --- |
| reservation_status_date | 926 | 0.007756 |
| country | 177 | 0.001483 |
| arrival_date_month | 12 | 0.000101 |
| assigned_room_type | 12 | 0.000101 |
| reserved_room_type | 10 | 8.4e-05 |
| market_segment | 8 | 6.7e-05 |
| meal | 5 | 4.2e-05 |
| distribution_channel | 5 | 4.2e-05 |
| customer_type | 4 | 3.4e-05 |
| deposit_type | 3 | 2.5e-05 |
| reservation_status | 3 | 2.5e-05 |
| hotel | 2 | 1.7e-05 |

## 高基数字段识别

| column | exists | unique_count | unique_rate | high_cardinality |
| --- | --- | --- | --- | --- |
| country | True | 177 | 0.001483 | True |
| agent | True | 333 | 0.002789 | True |
| company | True | 352 | 0.002948 | True |

## 明显异常值候选字段

| column | min | max | iqr_lower | iqr_upper | outlier_count | outlier_rate |
| --- | --- | --- | --- | --- | --- | --- |
| adr | -6.38 | 5400 | -15.775 | 211.065 | 3793 | 0.03177 |
| stays_in_week_nights | 0 | 50 | -2 | 6 | 3354 | 0.028093 |
| lead_time | 0 | 737 | -195 | 373 | 3005 | 0.02517 |
| total_of_special_requests | 0 | 5 | -1.5 | 2.5 | 2877 | 0.024097 |
| stays_in_weekend_nights | 0 | 19 | -3 | 5 | 265 | 0.00222 |
