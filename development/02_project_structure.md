# 阶段 02：项目目录结构

## 目标

创建可复现、可追踪、方便后续训练和评估的项目结构。

## 目录结构

```text
project/
- data/
  - raw/
    - hotel_bookings.csv
  - interim/
  - processed/
- notebooks/
- src/
  - config.py
  - utils.py
  - audit.py
  - split.py
  - preprocess.py
  - features.py
  - train_baseline.py
  - train_gbdt.py
  - tune.py
  - threshold.py
  - evaluate.py
  - explain.py
  - inference.py
- outputs/
  - reports/
  - metrics/
  - figures/
  - models/
- logs/
- requirements.txt
- README.md
```

## 要求

- 原始数据放入 `data/raw/`
- 中间数据放入 `data/interim/`
- 处理后数据放入 `data/processed/`
- 所有报告输出到 `outputs/reports/`
- 所有指标输出到 `outputs/metrics/`
- 所有图表输出到 `outputs/figures/`
- 所有模型文件输出到 `outputs/models/`
- 运行日志放入 `logs/`
- Python 运行和依赖管理统一使用 `uv`

