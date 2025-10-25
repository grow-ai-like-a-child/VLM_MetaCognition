# 脚本使用说明

## 🚀 快速上手

**如果你只想快速生成论文用的表格和图表**：

```bash
# 1. 安装依赖（如果还没安装）
pip install -r ../requirements.txt

# 2. 进入脚本目录
cd Model_Fitting/Data_tables_figures/scripts

# 3. 生成表格（1分钟）
cd tables
python generate_table1.py && python generate_table2.py && python generate_table3.py
cd ..

# 4. 生成图表（2分钟）
cd figures
python generate_figures_self_report.py && python generate_figures_logits.py
cd ..

# 完成！结果在 ../../results/ 目录
```

**结果文件**：
- 表格：`../../results/tables/table1_*.csv`, `table2_*.csv`, `table3_*.csv`
- 图表：`../../results/figures/publication/figure3_*.png`, `figure4_*.png`

## 📂 目录结构

```
scripts/
├── model_fitting/          # 模型拟合脚本
│   ├── run_selfreport_analysis.py
│   ├── run_logits_analysis.py
│   ├── vlm_metacog_fit_corrected.py
│   └── vlm_metacog_fit_fixed.py
├── tables/                 # 表格生成脚本
│   ├── generate_table1.py
│   ├── generate_table2.py
│   └── generate_table3.py
└── figures/                # 图表生成脚本
    ├── generate_figures_self_report.py
    └── generate_figures_logits.py
```

## ❓ 常见问题解答

### Q1: 我应该运行哪个脚本？
**A**: 如果你只想生成论文用的表格和图表，直接运行：
- 表格：`tables/generate_table*.py`
- 图表：`figures/generate_figures_*.py`

### Q2: 模型拟合需要重新运行吗？
**A**: 不需要！所有模型拟合结果已经完成，保存在 `../../data/model_fitting/` 目录。

### Q3: 运行时间多长？
**A**: 
- 表格生成：每个脚本 < 1分钟
- 图表生成：每个脚本 1-2分钟
- 模型拟合：35-50分钟（已完成，无需重新运行）

### Q4: 结果文件在哪里？
**A**: 
- 表格：`../../results/tables/`
- 图表：`../../results/figures/publication/` 和 `../../results/figures/supplementary/`

### Q5: 脚本运行失败怎么办？
**A**: 
- 检查路径：确保在正确的目录中运行
- 检查数据：确保输入数据文件存在
- 查看错误信息：脚本会显示详细的错误信息

## 🔧 模型拟合脚本

### Self-report分析

**文件**: `model_fitting/run_selfreport_analysis.py`

**功能**: 对Self-report置信度数据进行模型拟合和Bootstrap分析

**使用方法**:
```bash
cd scripts/model_fitting
python run_selfreport_analysis.py
```

**输出文件**:
- `../../data/model_fitting/vlm_selfreport_fits.csv`
- `../../data/model_fitting/vlm_selfreport_bootstrap.csv`

**运行时间**: 约35-50分钟（已完成）

**输出示例**:
```
================================================================================
VLM元认知模型拟合 - Self-report数据分析
================================================================================
开始时间: 2025-10-24 17:49:03

1. 加载数据...
   数据形状: (xxxx, xx)
   任务: ['Grid', 'Gabor', 'Brightness']
   VLM模型: ['qwen2.5-vl-7b', 'qwen2.5-vl-72b', ...]

2. 数据统计...
   qwen2.5-vl-7b:
     Grid: 896 个试次, 896 个唯一qid
     Gabor: 896 个试次, 896 个唯一qid
     Brightness: 896 个试次, 896 个唯一qid

3. 运行完整分析...
   这可能需要几分钟时间...
总共需要分析 18 个模型-任务组合
[1/18] 分析 qwen2.5-vl-7b - Grid (896 个试次)
    进行 300 次Bootstrap...
    ✅ Bootstrap完成 (x.x秒)
```

### Logits分析

**文件**: `model_fitting/run_logits_analysis.py`

**功能**: 对Logits-based置信度数据进行模型拟合和Bootstrap分析

**使用方法**:
```bash
cd scripts/model_fitting
python run_logits_analysis.py
```

**输出文件**:
- `../../data/model_fitting/vlm_logits_fits.csv`
- `../../data/model_fitting/vlm_logits_bootstrap.csv`

**运行时间**: 约35-50分钟（已完成）

**特点**:
- 支持断点续传（不会覆盖现有数据）
- 清晰的进度显示
- 错误处理和恢复

## 📊 表格生成脚本

### Table 1: 相关性分析

**文件**: `tables/generate_table1.py`

**功能**: 生成个体VLM的logits与self-report置信度相关性分析

**使用方法**:
```bash
cd scripts/tables
python generate_table1.py
```

**输出文件**:
- `../../results/tables/table1_individual_correlation.csv`
- `../../results/tables/table1_summary.csv`

**输出示例**:
```
============================================================
生成 Table 1: 个体VLM的logits与self-report置信度相关性
============================================================
✅ 找到原始数据文件
合并后数据: 16128 行
qwen2.5-vl-7b: ρ = 0.243, p = 1.77e-37, r = 0.192
qwen2.5-vl-72b: ρ = 0.144, p = 5.23e-14, r = 0.157
...

平均相关性: ρ = 0.211
R² = 0.039

✅ Table 1 生成完成:
   - ../../results/tables/table1_individual_correlation.csv
   - ../../results/tables/table1_summary.csv
```

### Table 2: 模型拟合对比

**文件**: `tables/generate_table2.py`

**功能**: 生成模型拟合结果对比和主导模型统计

**使用方法**:
```bash
cd scripts/tables
python generate_table2.py
```

**输出文件**:
- `../../results/tables/table2_model_fits.csv`
- `../../results/tables/table2_dominance_statistics.csv`
- `../../results/tables/table2_detailed_dominant_models.csv`

### Table 3: 方法比较

**文件**: `tables/generate_table3.py`

**功能**: 生成两种方法的比较汇总统计

**使用方法**:
```bash
cd scripts/tables
python generate_table3.py
```

**输出文件**:
- `../../results/tables/table3_method_comparison_summary.csv`
- `../../results/tables/table3_detailed_statistics.csv`

## 📈 图表生成脚本

### Self-report图表

**文件**: `figures/generate_figures_self_report.py`

**功能**: 生成基于Self-report方法的发表级图表

**使用方法**:
```bash
cd scripts/figures
python generate_figures_self_report.py
```

**输出文件**:
- `../../results/figures/publication/figure3_model_comparison.png/pdf/svg`
- `../../results/figures/supplementary/figureS1_summary.png`

**特点**:
- 生成多种格式（PNG、PDF、SVG）
- 发表级质量
- 自动保存中间数据

### Logits图表

**文件**: `figures/generate_figures_logits.py`

**功能**: 生成基于Logits方法的发表级图表

**使用方法**:
```bash
cd scripts/figures
python generate_figures_logits.py
```

**输出文件**:
- `../../results/figures/publication/figure4_model_comparison_logits.png/pdf/svg`
- `../../results/figures/supplementary/figureS1_summary_logits.png/pdf`

## ⚙️ 参数配置

### 模型拟合参数

在模型拟合脚本中可以调整以下参数：

```python
# Bootstrap次数
n_boot = 300  # 可调整为10、100等

# 随机重启次数
random_restarts = 1  # 可调整为3、5等

# 随机种子
seed = 42  # 确保结果可重复
```

### 图表参数

在图表生成脚本中可以调整：

```python
# 图表尺寸
figsize = (15, 10)

# DPI设置
dpi = 300

# 字体大小
font_size = 15
```

## 🚨 常见问题

### 1. 路径错误

**问题**: `FileNotFoundError: [Errno 2] No such file or directory`

**解决**: 确保在正确的目录中运行脚本
```bash
# 检查当前目录
pwd
# 应该显示: .../scripts/model_fitting 或 .../scripts/tables
```

### 2. 内存不足

**问题**: 运行过程中内存不足

**解决**: 
- 减少Bootstrap次数
- 关闭其他程序释放内存
- 使用更少的随机重启

### 3. 运行时间过长

**问题**: 脚本运行时间过长

**解决**:
- 使用快速测试版本（减少Bootstrap次数）
- 分批处理数据
- 检查是否有死循环

### 4. 输出文件为空

**问题**: 生成的文件为空或只有头部

**解决**:
- 检查输入数据文件是否存在
- 检查数据格式是否正确
- 查看错误日志

## 🔍 调试技巧

### 1. 启用详细输出

在脚本中添加调试信息：

```python
import logging
logging.basicConfig(level=logging.DEBUG)
```

### 2. 检查中间结果

在关键步骤后添加检查：

```python
print(f"数据形状: {df.shape}")
print(f"前5行数据:\n{df.head()}")
```

### 3. 使用小数据集测试

先用小数据集测试脚本功能：

```python
# 只处理前100行数据
df = df.head(100)
```

## 📝 脚本开发指南

### 添加新功能

1. **创建新脚本**: 在相应目录中创建新的Python文件
2. **遵循命名规范**: 使用描述性的文件名
3. **添加文档**: 在文件开头添加详细说明
4. **错误处理**: 添加适当的异常处理
5. **进度显示**: 为长时间运行的脚本添加进度显示

### 代码规范

- 使用有意义的变量名
- 添加适当的注释
- 遵循PEP 8代码风格
- 使用类型提示（可选）

## 📞 技术支持

如遇到问题，请：

1. 检查本README的故障排除部分
2. 查看脚本中的错误信息
3. 检查输入数据格式
4. 联系技术支持：[your.email@example.com]
