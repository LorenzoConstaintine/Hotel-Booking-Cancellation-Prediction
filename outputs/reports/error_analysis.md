# 误差分析报告

## 分析设置

- 主候选：`untuned CatBoost`，阈值 `0.26`
- 对照候选：`tuned LightGBM`，阈值 `0.23`
- 数据范围：测试集
- 数据来源：阶段 11 的现有预测概率，不重新训练模型

## 整体 FP/FN 概览

| candidate_name | threshold | rows | tn | fp | fn | tp | fp_rate | fn_rate | precision | recall |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| tuned LightGBM | 0.230000 | 10238 | 4663 | 1775 | 733 | 3067 | 0.173374 | 0.071596 | 0.633416 | 0.807105 |
| untuned CatBoost | 0.260000 | 10238 | 4922 | 1516 | 852 | 2948 | 0.148076 | 0.083219 | 0.660394 | 0.775789 |

## 主候选切片误差 Top 维度

### hotel

| value | rows | fp | fn | tp | tn | error_rate | fp_rate | fn_rate | precision | recall |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| City Hotel | 6684 | 1130 | 482 | 1965 | 3107 | 0.241173 | 0.169060 | 0.072113 | 0.634895 | 0.803024 |
| Resort Hotel | 3554 | 386 | 370 | 983 | 1815 | 0.212718 | 0.108610 | 0.104108 | 0.718042 | 0.726534 |

### arrival_date_month

| value | rows | fp | fn | tp | tn | error_rate | fp_rate | fn_rate | precision | recall |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| August | 4925 | 841 | 322 | 1494 | 2268 | 0.236142 | 0.170761 | 0.065381 | 0.639829 | 0.822687 |
| July | 5313 | 675 | 530 | 1454 | 2654 | 0.226802 | 0.127047 | 0.099755 | 0.682950 | 0.732863 |

### customer_type

| value | rows | fp | fn | tp | tn | error_rate | fp_rate | fn_rate | precision | recall |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Transient | 8727 | 1355 | 821 | 2791 | 3760 | 0.249341 | 0.155265 | 0.094076 | 0.673179 | 0.772702 |
| Transient-Party | 1258 | 154 | 27 | 128 | 949 | 0.143879 | 0.122417 | 0.021463 | 0.453901 | 0.825806 |
| Group | 50 | 2 | 3 | 4 | 41 | 0.100000 | 0.040000 | 0.060000 | 0.666667 | 0.571429 |
| Contract | 203 | 5 | 1 | 25 | 172 | 0.029557 | 0.024631 | 0.004926 | 0.833333 | 0.961538 |

### market_segment

| value | rows | fp | fn | tp | tn | error_rate | fp_rate | fn_rate | precision | recall |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Aviation | 5 | 0 | 2 | 0 | 3 | 0.400000 | 0.000000 | 0.400000 | 0.000000 | 0.000000 |
| Online TA | 6736 | 1217 | 673 | 2292 | 2554 | 0.280582 | 0.180671 | 0.099911 | 0.653178 | 0.773019 |
| Direct | 1375 | 128 | 137 | 128 | 982 | 0.192727 | 0.093091 | 0.099636 | 0.500000 | 0.483019 |
| Groups | 417 | 75 | 4 | 166 | 172 | 0.189448 | 0.179856 | 0.009592 | 0.688797 | 0.976471 |
| Corporate | 191 | 16 | 15 | 33 | 127 | 0.162304 | 0.083770 | 0.078534 | 0.673469 | 0.687500 |
| Complementary | 31 | 1 | 3 | 1 | 26 | 0.129032 | 0.032258 | 0.096774 | 0.500000 | 0.250000 |
| Offline TA/TO | 1483 | 79 | 18 | 328 | 1058 | 0.065408 | 0.053270 | 0.012138 | 0.805897 | 0.947977 |

### deposit_type

| value | rows | fp | fn | tp | tn | error_rate | fp_rate | fn_rate | precision | recall |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Refundable | 12 | 0 | 4 | 8 | 0 | 0.333333 | 0.000000 | 0.333333 | 1.000000 | 0.666667 |
| No Deposit | 9993 | 1516 | 848 | 2708 | 4921 | 0.236566 | 0.151706 | 0.084859 | 0.641098 | 0.761530 |
| Non Refund | 233 | 0 | 0 | 232 | 1 | 0.000000 | 0.000000 | 0.000000 | 1.000000 | 1.000000 |

### lead_time_bin

| value | rows | fp | fn | tp | tn | error_rate | fp_rate | fn_rate | precision | recall |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 181-365 | 2766 | 477 | 272 | 1015 | 1002 | 0.270788 | 0.172451 | 0.098337 | 0.680295 | 0.788656 |
| 8-30 | 1163 | 171 | 131 | 217 | 644 | 0.259673 | 0.147034 | 0.112640 | 0.559278 | 0.623563 |
| 31-90 | 1635 | 260 | 150 | 508 | 717 | 0.250765 | 0.159021 | 0.091743 | 0.661458 | 0.772036 |
| 91-180 | 3068 | 554 | 201 | 993 | 1320 | 0.246089 | 0.180574 | 0.065515 | 0.641888 | 0.831658 |
| 0-7 | 988 | 51 | 92 | 16 | 829 | 0.144737 | 0.051619 | 0.093117 | 0.238806 | 0.148148 |
| 366+ | 618 | 3 | 6 | 199 | 410 | 0.014563 | 0.004854 | 0.009709 | 0.985149 | 0.970732 |

### total_nights_bin

| value | rows | fp | fn | tp | tn | error_rate | fp_rate | fn_rate | precision | recall |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 4-7 | 4139 | 683 | 336 | 1323 | 1797 | 0.246195 | 0.165016 | 0.081179 | 0.659521 | 0.797468 |
| 0-1 | 1539 | 205 | 161 | 281 | 892 | 0.237817 | 0.133203 | 0.104613 | 0.578189 | 0.635747 |
| 2-3 | 3841 | 554 | 286 | 1097 | 1904 | 0.218693 | 0.144233 | 0.074460 | 0.664446 | 0.793203 |
| 15+ | 19 | 4 | 0 | 6 | 9 | 0.210526 | 0.210526 | 0.000000 | 0.600000 | 1.000000 |
| 8-14 | 700 | 70 | 69 | 241 | 320 | 0.198571 | 0.100000 | 0.098571 | 0.774920 | 0.777419 |

### country_high_freq

| value | rows | fp | fn | tp | tn | error_rate | fp_rate | fn_rate | precision | recall |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| SWE | 117 | 23 | 16 | 21 | 57 | 0.333333 | 0.196581 | 0.136752 | 0.477273 | 0.567568 |
| CHE | 244 | 19 | 57 | 48 | 120 | 0.311475 | 0.077869 | 0.233607 | 0.716418 | 0.457143 |
| IRL | 311 | 39 | 42 | 70 | 160 | 0.260450 | 0.125402 | 0.135048 | 0.642202 | 0.625000 |
| PRT | 2564 | 540 | 126 | 1142 | 756 | 0.259750 | 0.210608 | 0.049142 | 0.678954 | 0.900631 |
| Other | 1170 | 179 | 115 | 330 | 546 | 0.251282 | 0.152991 | 0.098291 | 0.648330 | 0.741573 |
| ESP | 938 | 135 | 98 | 283 | 422 | 0.248401 | 0.143923 | 0.104478 | 0.677033 | 0.742782 |
| BRA | 223 | 47 | 7 | 84 | 85 | 0.242152 | 0.210762 | 0.031390 | 0.641221 | 0.923077 |
| FRA | 894 | 96 | 119 | 170 | 509 | 0.240492 | 0.107383 | 0.133110 | 0.639098 | 0.588235 |
| ITA | 352 | 73 | 10 | 178 | 91 | 0.235795 | 0.207386 | 0.028409 | 0.709163 | 0.946809 |
| NLD | 192 | 12 | 25 | 25 | 130 | 0.192708 | 0.062500 | 0.130208 | 0.675676 | 0.500000 |

### is_repeated_guest

| value | rows | fp | fn | tp | tn | error_rate | fp_rate | fn_rate | precision | recall |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 0 | 10025 | 1507 | 842 | 2942 | 4734 | 0.234314 | 0.150324 | 0.083990 | 0.661272 | 0.777484 |
| 1 | 213 | 9 | 10 | 6 | 188 | 0.089202 | 0.042254 | 0.046948 | 0.400000 | 0.375000 |

## 高置信错误样本

以下样本用于定位错误模式，按错误置信度排序，每个候选和错误类型最多保留 20 条。

### untuned CatBoost FP

| row_index | y_true | y_probability | threshold | hotel | arrival_date_month | customer_type | market_segment | deposit_type | lead_time | total_nights | country | is_repeated_guest |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 117582 | 0 | 0.947270 | 0.260000 | City Hotel | August | Transient | Online TA | No Deposit | 133 | 2 | QAT | 0 |
| 118947 | 0 | 0.911993 | 0.260000 | City Hotel | August | Transient | Online TA | No Deposit | 175 | 8 | HUN | 0 |
| 117715 | 0 | 0.910261 | 0.260000 | City Hotel | July | Transient | Online TA | No Deposit | 125 | 9 | ITA | 0 |
| 39330 | 0 | 0.909714 | 0.260000 | Resort Hotel | August | Transient | Online TA | No Deposit | 197 | 10 | PRT | 0 |
| 119336 | 0 | 0.893304 | 0.260000 | City Hotel | August | Transient | Online TA | No Deposit | 103 | 5 | CHN | 0 |
| 117635 | 0 | 0.893216 | 0.260000 | City Hotel | July | Transient | Online TA | No Deposit | 143 | 7 | ITA | 0 |
| 117200 | 0 | 0.892266 | 0.260000 | City Hotel | July | Transient | Online TA | No Deposit | 56 | 2 | CHN | 0 |
| 119345 | 0 | 0.886545 | 0.260000 | City Hotel | August | Transient | Online TA | No Deposit | 194 | 3 | ZAF | 0 |
| 118127 | 0 | 0.884773 | 0.260000 | City Hotel | August | Transient | Online TA | No Deposit | 215 | 3 | MAR | 0 |
| 116900 | 0 | 0.883025 | 0.260000 | City Hotel | July | Transient | Online TA | No Deposit | 90 | 3 | BRA | 0 |

### untuned CatBoost FN

| row_index | y_true | y_probability | threshold | hotel | arrival_date_month | customer_type | market_segment | deposit_type | lead_time | total_nights | country | is_repeated_guest |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 12507 | 1 | 0.011381 | 0.260000 | Resort Hotel | July | Transient | Online TA | No Deposit | 219 | 7 | GBR | 0 |
| 13320 | 1 | 0.013009 | 0.260000 | Resort Hotel | August | Contract | Offline TA/TO | No Deposit | 184 | 5 | GBR | 0 |
| 73595 | 1 | 0.016229 | 0.260000 | City Hotel | August | Transient | Online TA | No Deposit | 116 | 1 | GBR | 0 |
| 73598 | 1 | 0.017454 | 0.260000 | City Hotel | August | Transient | Online TA | No Deposit | 116 | 1 | GBR | 0 |
| 71957 | 1 | 0.018628 | 0.260000 | City Hotel | July | Transient | Online TA | No Deposit | 31 | 2 | CHE | 0 |
| 108459 | 1 | 0.021716 | 0.260000 | City Hotel | July | Transient | Direct | No Deposit | 31 | 2 | USA | 1 |
| 12704 | 1 | 0.022254 | 0.260000 | Resort Hotel | July | Transient | Online TA | No Deposit | 0 | 1 | ESP | 0 |
| 71285 | 1 | 0.024399 | 0.260000 | City Hotel | July | Transient-Party | Online TA | No Deposit | 260 | 3 | AUT | 0 |
| 71953 | 1 | 0.025261 | 0.260000 | City Hotel | July | Transient | Online TA | No Deposit | 0 | 1 | FRA | 0 |
| 13437 | 1 | 0.025831 | 0.260000 | Resort Hotel | August | Transient | Online TA | No Deposit | 6 | 1 | ESP | 0 |

### tuned LightGBM FP

| row_index | y_true | y_probability | threshold | hotel | arrival_date_month | customer_type | market_segment | deposit_type | lead_time | total_nights | country | is_repeated_guest |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 115334 | 0 | 0.972459 | 0.230000 | City Hotel | July | Transient | Online TA | No Deposit | 116 | 2 | ATF | 0 |
| 118613 | 0 | 0.923832 | 0.230000 | City Hotel | August | Transient | Online TA | No Deposit | 297 | 12 | PRT | 0 |
| 39330 | 0 | 0.914150 | 0.230000 | Resort Hotel | August | Transient | Online TA | No Deposit | 197 | 10 | PRT | 0 |
| 118222 | 0 | 0.908063 | 0.230000 | City Hotel | August | Transient | Online TA | No Deposit | 28 | 3 | ZAF | 0 |
| 115117 | 0 | 0.892937 | 0.230000 | City Hotel | July | Transient | Online TA | No Deposit | 103 | 1 | ESP | 0 |
| 38114 | 0 | 0.889845 | 0.230000 | Resort Hotel | July | Transient | Online TA | No Deposit | 52 | 2 | PRT | 0 |
| 117602 | 0 | 0.883147 | 0.230000 | City Hotel | August | Transient | Online TA | No Deposit | 68 | 2 | ESP | 0 |
| 119336 | 0 | 0.882759 | 0.230000 | City Hotel | August | Transient | Online TA | No Deposit | 103 | 5 | CHN | 0 |
| 115293 | 0 | 0.882363 | 0.230000 | City Hotel | July | Transient | Online TA | No Deposit | 27 | 2 | BRA | 0 |
| 39286 | 0 | 0.876000 | 0.230000 | Resort Hotel | August | Transient | Online TA | No Deposit | 327 | 9 | PRT | 0 |

### tuned LightGBM FN

| row_index | y_true | y_probability | threshold | hotel | arrival_date_month | customer_type | market_segment | deposit_type | lead_time | total_nights | country | is_repeated_guest |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 13320 | 1 | 0.006271 | 0.230000 | Resort Hotel | August | Contract | Offline TA/TO | No Deposit | 184 | 5 | GBR | 0 |
| 12594 | 1 | 0.012649 | 0.230000 | Resort Hotel | July | Transient | Direct | No Deposit | 326 | 7 | IRL | 0 |
| 13533 | 1 | 0.014319 | 0.230000 | Resort Hotel | August | Transient | Online TA | No Deposit | 203 | 12 | AZE | 0 |
| 71285 | 1 | 0.016672 | 0.230000 | City Hotel | July | Transient-Party | Online TA | No Deposit | 260 | 3 | AUT | 0 |
| 108459 | 1 | 0.016889 | 0.230000 | City Hotel | July | Transient | Direct | No Deposit | 31 | 2 | USA | 1 |
| 71342 | 1 | 0.019578 | 0.230000 | City Hotel | July | Transient | Online TA | No Deposit | 0 | 1 | BEL | 0 |
| 71953 | 1 | 0.020897 | 0.230000 | City Hotel | July | Transient | Online TA | No Deposit | 0 | 1 | FRA | 0 |
| 72530 | 1 | 0.021627 | 0.230000 | City Hotel | July | Transient | Online TA | No Deposit | 47 | 3 | BEL | 0 |
| 73598 | 1 | 0.022564 | 0.230000 | City Hotel | August | Transient | Online TA | No Deposit | 116 | 1 | GBR | 0 |
| 13026 | 1 | 0.023644 | 0.230000 | Resort Hotel | July | Transient | Online TA | No Deposit | 4 | 2 | USA | 0 |

## 结论

- `untuned CatBoost` 相比 `tuned LightGBM` FP 更少、FN 更多，整体更偏保守。
- 当前仍建议以 `untuned CatBoost` 作为最终模型主候选，因为其测试集 F1 和准确率略优于对照模型。
- 下一阶段模型解释应重点查看导致 FP/FN 的高风险特征，例如押金类型、提前期、市场渠道、客户类型和国家地区。
