# 数据文件说明

## 📂 数据文件结构

本文件夹包含论文分析所需的所有原始数据和分析输出数据。

## 📊 原始数据

### Logits数据
- **`logits/vlm_merged_models_logits_only.csv`**
  - 包含基于logits的置信度数据
  - 列: model, task, difficulty_level, confidence, choice, accuracy
  - 置信度范围: 1-5 (基于概率差异映射)

### Self-report数据  
- **`self_report/vlm_merged_models.csv`**
  - 包含VLM直接报告的置信度数据
  - 列: model, task, difficulty_level, confidence, choice, accuracy
  - 置信度范围: 1-5 (直接报告)

## 🔬 分析输出数据

### 模型拟合结果
- **`analysis_outputs/model_fits.csv`**
  - Self-report方法的模型拟合结果
  - 列: model, task, vlm, AIC, BIC, log_likelihood
  - 包含所有VLM-任务-模型组合的拟合指标

- **`analysis_outputs/vlm_metacognition_logits_300boot_realtime_fits.csv`**
  - Logits方法的模型拟合结果
  - 列: model, task, vlm, AIC, BIC, log_likelihood
  - 包含所有VLM-任务-模型组合的拟合指标

### Bootstrap分析结果
- **`analysis_outputs/bootstrap_results.csv`**
  - Self-report方法的bootstrap分析结果
  - 列: model, task, vlm, win_rate, p_exc
  - 基于300次重采样的模型胜率统计

- **`analysis_outputs/vlm_metacognition_logits_300boot_realtime_bootstrap.csv`**
  - Logits方法的bootstrap分析结果
  - 列: model, task, vlm, win_rate, p_exc
  - 基于300次重采样的模型胜率统计

## 📈 图表分析数据

### 任务级别指标
- **`figure_data/grid_metrics.csv`**: Grid任务的模型比较指标
- **`figure_data/gabor_metrics.csv`**: Gabor任务的模型比较指标  
- **`figure_data/brightness_metrics.csv`**: Brightness任务的模型比较指标

每个文件包含:
- `model`: 认知模型名称
- `sum_delta_aic`: 累积ΔAIC
- `p_model`: 模型后验概率
- `p_exc`: 超越概率
- `win_rate`: Bootstrap胜率

### 全局汇总
- **`figure_data/summary_all_tasks.csv`**: 所有任务的汇总数据
- 包含所有任务和模型的综合比较结果

## 🔍 数据特征

### VLM模型 (6个)
- gemma3_27b (Google)
- kimi-vl-a3b (Moonshot)  
- ovis2_34b (OpenGVLab)
- qwen2.5-vl-32b (Alibaba)
- qwen2.5-vl-72b (Alibaba)
- qwen2.5-vl-7b (Alibaba)

### 视觉任务 (3个)
- **Grid**: 网格模式识别任务
- **Gabor**: Gabor滤波器模式任务
- **Brightness**: 亮度比较任务

### 认知模型 (7个)
- **PE**: Positive-Evidence模型
- **WEV**: Weighted-Evidence-Visibility模型
- **LogN**: Log-Normal模型
- **SDT**: Signal Detection Theory模型
- **SDT+**: SDT变体1
- **SDT++**: SDT变体2
- **BCH**: Bayesian Confidence Hypothesis模型

## 📋 数据使用说明

### 加载数据
```python
import pandas as pd

# 加载原始数据
logits_data = pd.read_csv('logits/vlm_merged_models_logits_only.csv')
self_report_data = pd.read_csv('self_report/vlm_merged_models.csv')

# 加载分析结果
model_fits = pd.read_csv('analysis_outputs/model_fits.csv')
bootstrap_results = pd.read_csv('analysis_outputs/bootstrap_results.csv')
```

### 数据验证
所有数据文件都经过完整性检查：
- 无缺失值
- 数据类型正确
- 数值范围合理
- 模型和任务名称一致

## 🔧 数据生成

这些数据文件由以下脚本生成：
- `scripts/generate_table*.py`: 生成表格相关数据
- `scripts/generate_figures_*.py`: 生成图表分析数据

运行 `scripts/generate_all.py` 可以重新生成所有分析数据。

## 📊 数据统计

### 样本量
- 总试验数: 16,128
- 每个VLM: 2,688试验
- 每个任务: 5,376试验
- 每个VLM-任务组合: 896试验

### 置信度分布
- **Self-report**: 高度集中在高置信度 (均值=4.443)
- **Logits**: 相对分散 (均值=3.783)

---

**注意**: 所有数据文件都经过质量检查，确保分析结果的可靠性和可重现性。