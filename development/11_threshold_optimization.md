# 阶段 11：阈值优化

## 目标

不要默认使用 0.5 阈值。最佳模型必须基于验证集概率进行阈值优化。

## 阈值搜索

对最佳模型输出验证集概率后，遍历阈值：

- 0.05 到 0.95
- 步长 0.01

## 选择三套阈值

- 最大化 F1 的阈值
- 偏高 Recall 的阈值
- 偏高 Precision 的阈值

## 输出文件

- `outputs/reports/threshold_report.md`
- `outputs/figures/threshold_curve.png`

## 完成标准

- 阈值曲线已生成
- 三套候选阈值已明确
- 最终阈值选择有指标依据

