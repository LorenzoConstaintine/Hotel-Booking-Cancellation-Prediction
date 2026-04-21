# 阶段 06：预处理方案

## 目标

实现统一、可配置、可复现的预处理器。预处理器必须只在训练集 fit，再应用到验证集和测试集。

## 缺失值处理

### 数值列

- `children` 缺失填 0
- 其他数值列默认使用中位数填补

### 类别列

- `agent`、`company` 中的缺失或 `"NULL"` 保留为合法类别，例如：
  - `"NoAgent"`
  - `"NoCompany"`
- 其他类别列缺失统一填 `"Unknown"`

## 异常值处理

实现可配置异常值处理策略：

- `none`
- `winsorize_1_99`
- `winsorize_0.5_99.5`

优先应用到：

- `adr`
- `lead_time`
- `stays_in_week_nights`
- `stays_in_weekend_nights`
- `adults`
- `children`
- `babies`

同时输出异常值报告：

- 每列被截尾的样本占比
- 极端值示例

## 编码策略

不要只实现一种编码，必须实现三种可切换方案。

### 方案 A：one-hot 为主

- 低基数类别列：One-Hot Encoding
- 高基数类别列：保留为 label / count / frequency encoding

### 方案 B：label encoding 为主

- 所有类别列做 Label Encoding
- 仅用于树模型对照实验，不作为唯一最终方案

### 方案 C：CatBoost 原生类别

- 保留原始类别列
- 仅做最少清洗
- 让 CatBoost 原生处理类别特征

## 数值缩放

实现可配置：

- `none`
- `standard_scaler`
- `robust_scaler`

要求：

- LogisticRegression 用 `standard_scaler`
- 树模型默认 `none`

## 完成标准

- 预处理器支持缺失值处理、异常值处理、编码策略和缩放策略配置
- 不存在全量数据 fit 编码器或缩放器的问题
- 异常值报告已输出

