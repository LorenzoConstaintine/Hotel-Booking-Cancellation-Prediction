# Agents 固定要求

## 响应语言

- 始终使用简体中文响应。

## 环境管理

- 所有 Python 环境、依赖安装、脚本运行都使用 `uv` 管理。
- 示例命令：

```bash
uv run python src/audit.py
uv add pandas scikit-learn
```

## 开发流程约束

- 必须按照 `development/00_master_plan.md` 的阶段顺序推进。
- 每完成一个阶段后，将总控目录中的对应条目标记为 `[x]`。
- 每完成一次开发任务后，都要执行一次 git 提交。
- 不得跳过数据审计、泄漏控制、数据切分、基础预处理和 baseline，直接进入强模型或调参。

## 数据处理决策

- 保留完全重复行，保持原始数据分布。
- 后续训练、切分、预处理默认不得删除重复行，除非用户明确改变该决策。

## 数据泄漏约束

- 禁止把 `reservation_status` 放进训练特征。
- 禁止把 `reservation_status_date` 放进训练特征。
- 禁止先对全量数据 fit 编码器、缩放器、目标编码器或任何依赖统计量的处理器，再切分训练、验证、测试集。
- 所有依赖统计量的处理器必须只在训练集 fit。

## 实验记录约束

- 每一次实验必须记录参数、特征版本、预处理版本、切分方式和指标。
- 实验记录统一写入 `outputs/metrics/experiment_log.csv`。
- 模型对比不能只看 accuracy，必须至少包含 ROC-AUC、F1、Precision、Recall 和 PR-AUC。

## 交付约束

- 最终必须保存模型文件、预处理器、特征清单、最优阈值和测试集指标。
- 最终必须提供 README 和可命令行调用的 `src/inference.py`。
