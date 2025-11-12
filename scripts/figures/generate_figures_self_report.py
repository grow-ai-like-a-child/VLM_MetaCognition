#!/usr/bin/env python3
"""
Integrated VLM Metacognition Analysis and Plotting System
一体化脚本：从拟合数据到图表生成

功能：
1. 读取model_fits.csv和bootstrap_results.csv
2. 计算AIC、winrate、p_exc等指标
3. 生成figure3_model_comparison和figureS1_summary图表

使用方法：
python3 integrated_analysis.py

Methodology based on:
- Rigoux et al. (2014). Bayesian model selection for group studies. NeuroImage.
- Shekhar & Rahnev (2025). Hierarchical Bayesian model comparison in metacognition.

This script implements both fixed-effects (summed ΔAIC) and random-effects Bayesian 
model selection (p_model, p_exc) following the framework by Rigoux et al. (2014).
Random-effects analysis allows model preferences to vary across individual VLMs,
while fixed-effects assumes all VLMs use the same underlying model.
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
from datetime import datetime
import os

# Set font and style
plt.rcParams['font.sans-serif'] = ['Arial', 'DejaVu Sans']
plt.rcParams['axes.unicode_minus'] = False
plt.rcParams['font.size'] = 15
plt.rcParams['axes.labelsize'] = 16
plt.rcParams['axes.titlesize'] = 18
plt.rcParams['xtick.labelsize'] = 14
plt.rcParams['ytick.labelsize'] = 14
plt.rcParams['font.family'] = 'sans-serif'

def clip01(x):
    """Clip values to [1e-10, 1-1e-10]"""
    return np.clip(x, 1e-10, 1 - 1e-10)

def calculate_model_posterior_from_ic(ic_matrix):
    """
    从IC矩阵（AIC或BIC）计算模型后验概率
    
    参数:
        ic_matrix: shape (n_subjects, n_models) 的IC矩阵（AIC或BIC）
    
    返回:
        posterior: shape (n_models,)，每个模型的平均后验概率
        subject_posteriors: shape (n_subjects, n_models)，每个被试的后验
    """
    # 计算delta IC (相对于每个被试的最佳模型)
    min_ic = np.min(ic_matrix, axis=1, keepdims=True)
    delta_ic = ic_matrix - min_ic
    
    # 转换为后验概率: p(m|y) ∝ exp(-ΔIC/2)
    log_posterior = -delta_ic / 2
    # 数值稳定性: 减去最大值
    log_posterior = log_posterior - np.max(log_posterior, axis=1, keepdims=True)
    posterior = np.exp(log_posterior)
    
    # 归一化
    posterior = posterior / np.sum(posterior, axis=1, keepdims=True)
    
    # 汇总：平均后验
    mean_posterior = np.mean(posterior, axis=0)
    
    return mean_posterior, posterior

def calculate_exceedance_probability(ic_matrix, n_samples=10000, alpha0=1.0, seed=0):
    """
    计算超越概率和模型概率（基于AIC/BIC）
    
    参数:
        ic_matrix: shape (n_subjects, n_models) 的IC矩阵
        n_samples: 采样次数
        alpha0: Dirichlet先验参数
        seed: 随机种子，确保可复现
    
    返回:
        p_exc: 超越概率
        p_model: 模型概率
        alpha: Dirichlet参数
    """
    # 计算每个被试的模型后验（使用IC而非BIC）
    _, subject_posteriors = calculate_model_posterior_from_ic(ic_matrix)
    
    # 估计Dirichlet参数（使用VBA Toolbox方法）
    # 论文方法: α_m = α_0 + Σ_s q_{s,m}
    # 参考: Rigoux et al. (2014) Bayesian model selection for group studies
    alpha = alpha0 + np.sum(subject_posteriors, axis=0)
    
    # 计算p_model（模型频率，论文右列主图用的）
    # p_model = E[r] = α_m / Σ α_j
    p_model = alpha / np.sum(alpha)
    
    # 从Dirichlet采样（使用随机种子确保可复现）
    rng = np.random.default_rng(seed)
    samples = rng.dirichlet(alpha, size=n_samples)
    
    # 计算超越概率：使用argmax计数（修正浮点相等问题）
    winners = np.argmax(samples, axis=1)
    p_exc = np.bincount(winners, minlength=alpha.size) / float(n_samples)
    
    return p_exc, p_model, alpha

def calculate_pexc_for_task(fits_df, task):
    """
    为特定任务计算p_exc和p_model
    
    返回:
        DataFrame with columns: model, p_exc, p_model, alpha
    """
    task_data = fits_df[fits_df['task'] == task].copy()
    
    # 构建AIC矩阵: rows=VLMs, cols=models (本文使用AIC进行模型比较)
    aic_pivot = task_data.pivot(index='vlm', columns='model', values='AIC')
    
    # 确保所有VLM都有相同的模型
    if aic_pivot.isnull().any().any():
        print(f"  警告: {task}任务有缺失数据，将删除不完整的VLM")
        aic_pivot = aic_pivot.dropna()
    
    ic_matrix = aic_pivot.values
    models = aic_pivot.columns.tolist()
    
    # 计算p_exc和p_model
    p_exc, p_model, alpha = calculate_exceedance_probability(ic_matrix, n_samples=10000, alpha0=1.0, seed=0)
    
    # 构建结果
    result = pd.DataFrame({
        'model': models,
        'p_exc': p_exc,
        'p_model': p_model,
        'alpha': alpha
    })
    
    return result

def prepare_aic_summary(fits_df, task):
    """
    准备AIC汇总数据（使用全局参照法，使最佳模型delta=0）
    
    返回:
        DataFrame with columns: model, sum_delta_AIC, mean_AIC, std_AIC, n_vlms
    """
    task_data = fits_df[fits_df['task'] == task].copy()
    
    # 方法2（全局参照法）：先求和AIC，再计算delta
    # 1. 对每个模型，求和所有VLM的AIC
    sum_aic_by_model = task_data.groupby('model')['AIC'].sum()
    
    # 2. 找到最小的sum_AIC（全局最佳模型）
    min_sum_aic = sum_aic_by_model.min()
    
    # 3. 计算每个模型相对于全局最佳的delta
    sum_delta_aic_global = sum_aic_by_model - min_sum_aic
    
    # 4. 同时计算std（跨VLM的标准差）
    aic_stats = task_data.groupby('model').agg({
        'AIC': ['mean', 'std', 'count']
    }).reset_index()
    aic_stats.columns = ['model', 'mean_AIC', 'std_AIC', 'n_vlms']
    
    # 5. 合并数据
    summary = pd.DataFrame({
        'model': sum_delta_aic_global.index,
        'sum_delta_AIC': sum_delta_aic_global.values
    })
    summary = summary.merge(aic_stats, on='model', how='left')
    
    # 6. 计算mean_delta_AIC和std_delta_AIC（正确方法）
    std_delta_list = []
    for model in summary['model']:
        model_deltas = []
        for vlm in task_data['vlm'].unique():
            vlm_data = task_data[task_data['vlm'] == vlm]
            # 该VLM上所有模型的最小AIC
            min_aic_in_vlm = vlm_data['AIC'].min()
            # 该模型在该VLM上的AIC
            model_aic = vlm_data[vlm_data['model'] == model]['AIC'].values
            if len(model_aic) > 0:
                delta = model_aic[0] - min_aic_in_vlm
                model_deltas.append(delta)
        
        std_delta = np.std(model_deltas) if len(model_deltas) > 0 else 0
        std_delta_list.append(std_delta)
    
    summary['std_delta_AIC'] = std_delta_list
    summary['mean_delta_AIC'] = summary['sum_delta_AIC'] / summary['n_vlms']
    
    # 按sum_delta_AIC排序
    summary = summary.sort_values('sum_delta_AIC').reset_index(drop=True)
    
    return summary

def prepare_winrate_summary(bootstrap_df, task):
    """
    准备win_rate汇总数据
    
    返回:
        DataFrame with columns: model, mean_win_rate, std_win_rate, sem_win_rate, n_vlms
    """
    task_data = bootstrap_df[bootstrap_df['task'] == task].copy()
    
    if len(task_data) == 0:
        # 如果没有bootstrap数据，返回空结果
        models = ['PE', 'WEV', 'LogN', 'SDT', 'SDT+', 'SDT++', 'BCH']
        return pd.DataFrame({
            'model': models,
            'mean_win_rate': [0] * len(models),
            'std_win_rate': [0] * len(models),
            'sem_win_rate': [0] * len(models),
            'n_vlms': [0] * len(models)
        })
    
    # 计算每个模型的win rate统计
    winrate_stats = task_data.groupby('model').agg({
        'win_rate': ['mean', 'std', 'count']
    }).reset_index()
    winrate_stats.columns = ['model', 'mean_win_rate', 'std_win_rate', 'n_vlms']
    
    # 计算标准误差
    winrate_stats['sem_win_rate'] = winrate_stats['std_win_rate'] / np.sqrt(winrate_stats['n_vlms'])
    
    return winrate_stats

def plot_task_panel(ax_aic, ax_pmodel, task, task_color, panel_label, aic_summary, winrate_summary, pexc_result):
    """
    绘制单个任务的面板
    """
    # 合并所有数据
    combined = aic_summary.merge(winrate_summary, on='model', how='outer')
    combined = combined.merge(pexc_result, on='model', how='outer')
    
    # =====================
    # Left plot: AIC analysis
    # =====================
    
    # Sort by sum_delta_AIC
    aic_sorted = combined.sort_values('sum_delta_AIC', ascending=True).copy()
    
    models = aic_sorted['model'].values
    sum_delta_aic = aic_sorted['sum_delta_AIC'].values
    
    # 检查是否有bootstrap置信区间列
    if 'bootstrap_ci_lower' in aic_sorted.columns and 'bootstrap_ci_upper' in aic_sorted.columns:
        ci_lower = aic_sorted['bootstrap_ci_lower'].values
        ci_upper = aic_sorted['bootstrap_ci_upper'].values
    else:
        # 如果没有bootstrap置信区间，使用标准误差作为误差
        std_delta = aic_sorted['std_delta_AIC'].values
        # 智能匹配 n_vlms 列名（避免 _x 后缀导致的 KeyError）
        n_vlms_col = [col for col in aic_sorted.columns if col.startswith('n_vlms')][0]
        n_vlms = aic_sorted[n_vlms_col].values
        se_delta = std_delta / np.sqrt(n_vlms)  # 标准误差
        ci_lower = sum_delta_aic - 1.96 * se_delta
        ci_upper = sum_delta_aic + 1.96 * se_delta
    n_models = len(models)
    
    # Plot main figure
    # Reverse y_pos so that best model (smallest AIC) is at top
    y_pos = np.arange(n_models)[::-1]
    
    # 计算bootstrap置信区间的误差
    error_lower = sum_delta_aic - ci_lower
    error_upper = ci_upper - sum_delta_aic
    
    # 最佳模型（delta=0）不应该有误差线
    error_lower = np.where(sum_delta_aic == 0, 0, error_lower)
    error_upper = np.where(sum_delta_aic == 0, 0, error_upper)
    
    bars_aic = ax_aic.barh(y_pos, sum_delta_aic, 
                          xerr=[error_lower, error_upper],
                          color=task_color, alpha=0.7, edgecolor='black', 
                          linewidth=0.5, error_kw={'linewidth': 1, 'ecolor': 'black'})
    
    # Gradient color (dark to light)
    for i, bar in enumerate(bars_aic):
        alpha = 0.9 - (i / n_models) * 0.6  # From 0.9 to 0.3
        bar.set_alpha(alpha)
    
    ax_aic.set_yticks(y_pos)
    ax_aic.set_yticklabels(models, fontsize=14, weight='bold')
    ax_aic.set_xlabel('Sum (AIC$_{model}$ - AIC$_{best}$)', fontsize=16)
    # Set xlim to start from 0 (best model at x=0)
    ax_aic.set_xlim(0, max(sum_delta_aic) * 1.1)
    # Remove title, will be added with panel label
    ax_aic.axvline(0, color='black', linewidth=1, linestyle='--', alpha=0.5)
    ax_aic.spines['top'].set_visible(False)
    ax_aic.spines['right'].set_visible(False)
    ax_aic.grid(axis='x', alpha=0.3, linestyle='--')
    
    # Add "Most/Least likely model" labels with double arrow
    ax_aic.text(-0.18, 0.95, 'Most likely\nmodel', 
                transform=ax_aic.transAxes, ha='right', va='top', 
                fontsize=13, style='italic', color='black')
    ax_aic.text(-0.18, 0.05, 'Least likely\nmodel', 
                transform=ax_aic.transAxes, ha='right', va='bottom', 
                fontsize=13, style='italic', color='black')
    
    # Add double-headed arrow between labels (shortened)
    ax_aic.annotate('', xy=(-0.22, 0.80), xytext=(-0.22, 0.20),
                    xycoords='axes fraction', textcoords='axes fraction',
                    arrowprops=dict(arrowstyle='<->', color='black', lw=1.5))
    
    # Inset: Top 2 AIC details (excluding the best model with delta=0)
    if n_models >= 2:
        # Create inset - positioned at top-right to avoid blocking long bars
        inset_aic = ax_aic.inset_axes([0.58, 0.75, 0.28, 0.20])
        # Exclude the best model (delta=0) and show next 2
        top2 = aic_sorted[aic_sorted['sum_delta_AIC'] > 0].head(2)
        top2_models = top2['model'].values
        top2_aic = top2['sum_delta_AIC'].values
        
        # 检查是否有bootstrap置信区间列
        if 'bootstrap_ci_lower' in top2.columns and 'bootstrap_ci_upper' in top2.columns:
            top2_ci_lower = top2['bootstrap_ci_lower'].values
            top2_ci_upper = top2['bootstrap_ci_upper'].values
        else:
            # 如果没有bootstrap置信区间，使用标准误差作为误差
            top2_std_delta = top2['std_delta_AIC'].values
            top2_n_vlms = top2['n_vlms_x'].values
            top2_se_delta = top2_std_delta / np.sqrt(top2_n_vlms)  # 标准误差
            top2_ci_lower = top2_aic - 1.96 * top2_se_delta
            top2_ci_upper = top2_aic + 1.96 * top2_se_delta
        
        # 计算bootstrap置信区间的误差
        top2_error_lower = top2_aic - top2_ci_lower
        top2_error_upper = top2_ci_upper - top2_aic
        
        # Reverse y for inset too
        y_inset = np.arange(2)[::-1]
        inset_aic.barh(y_inset, top2_aic, xerr=[top2_error_lower, top2_error_upper], 
                      color=task_color, alpha=0.8, edgecolor='black', 
                      linewidth=0.5, error_kw={'linewidth': 1})
        inset_aic.set_yticks(y_inset)
        inset_aic.set_yticklabels(top2_models, fontsize=12)
        inset_aic.set_xlabel('Sum ΔAIC', fontsize=12)
        # Set xlim to start from 0 for inset too
        inset_aic.set_xlim(0, max(top2_ci_upper) * 1.2)
        inset_aic.tick_params(labelsize=11)
        inset_aic.grid(axis='x', alpha=0.3)
        inset_aic.spines['top'].set_visible(False)
        inset_aic.spines['right'].set_visible(False)
        inset_aic.patch.set_facecolor('white')
        inset_aic.patch.set_alpha(0.9)
    
    # Add panel label with task name
    ax_aic.text(-0.35, 1.05, f'{panel_label}  {task} Task', transform=ax_aic.transAxes, 
                fontsize=18, weight='bold', va='top', ha='left')
    
    # =====================
    # Right plot: p_model analysis
    # =====================
    
    # Sort by p_model (descending)
    pmodel_sorted = combined.sort_values('p_model', ascending=False).copy()
    models_pmodel = pmodel_sorted['model'].values
    p_model_values = pmodel_sorted['p_model'].values
    n_models_pmodel = len(models_pmodel)
    
    # Reverse y_pos for p_model plot
    y_pos_pmodel = np.arange(n_models_pmodel)[::-1]
    
    # Set minimum visible width for zero or very small value bars
    min_width = 0.01
    p_model_display = np.where(p_model_values < min_width, min_width, p_model_values)
    
    bars_pmodel = ax_pmodel.barh(y_pos_pmodel, p_model_display, 
                                 color=task_color, alpha=0.7, edgecolor='black', 
                                 linewidth=0.5)
    
    # Gradient color
    for i, bar in enumerate(bars_pmodel):
        alpha = 0.9 - (i / n_models_pmodel) * 0.6
        bar.set_alpha(alpha)
    
    ax_pmodel.set_yticks(y_pos_pmodel)
    ax_pmodel.set_yticklabels(models_pmodel, fontsize=14, weight='bold')
    ax_pmodel.set_xlabel('p_model', fontsize=16)
    ax_pmodel.set_xlim(0, max(p_model_values) * 1.1)
    ax_pmodel.grid(axis='x', alpha=0.3, linestyle='--')
    ax_pmodel.spines['top'].set_visible(False)
    ax_pmodel.spines['right'].set_visible(False)
    
    # Inset: p_exc details
    inset_pexc = ax_pmodel.inset_axes([0.65, 0.20, 0.42, 0.30])
    pexc_values = pmodel_sorted['p_exc'].values
    inset_pexc.barh(y_pos_pmodel, pexc_values, color=task_color, alpha=0.8, 
                   edgecolor='black', linewidth=0.5)
    inset_pexc.set_yticks(y_pos_pmodel)
    inset_pexc.set_yticklabels(models_pmodel, fontsize=12)
    inset_pexc.set_xlabel('p_exc', fontsize=12)
    inset_pexc.set_xlim(0, max(pexc_values) * 1.1)
    inset_pexc.grid(axis='x', alpha=0.3)
    inset_pexc.spines['top'].set_visible(False)
    inset_pexc.spines['right'].set_visible(False)
    inset_pexc.patch.set_facecolor('white')
    inset_pexc.patch.set_alpha(0.9)
    inset_pexc.tick_params(labelsize=11)

def create_publication_figure(all_task_data):
    """
    创建主图：figure3_model_comparison
    """
    print("\n" + "=" * 80)
    print("Generating publication-style figure")
    print("=" * 80)
    
    # Create figure with subplots
    fig = plt.figure(figsize=(12, 12))
    gs = gridspec.GridSpec(3, 2, height_ratios=[1, 1, 1], width_ratios=[1, 1], 
                          hspace=0.4, wspace=0.3, left=0.12, right=0.95, top=0.95, bottom=0.05)
    
    tasks = ['Grid', 'Gabor', 'Brightness']
    colors = ['#D62728', '#1F77B4', '#2CA02C']
    labels = ['a', 'b', 'c']
    
    for i, (task, color, label) in enumerate(zip(tasks, colors, labels)):
        print(f"\nPlotting {task} task...")
        
        # Get data for this task
        task_data = all_task_data[task]
        aic_summary = task_data['aic_summary']
        winrate_summary = task_data['winrate_summary']
        pexc_result = task_data['pexc_result']
        
        # Create subplots
        ax_aic = fig.add_subplot(gs[i, 0])
        ax_pmodel = fig.add_subplot(gs[i, 1])
        
        # Plot task panel
        plot_task_panel(ax_aic, ax_pmodel, task, color, label, 
                       aic_summary, winrate_summary, pexc_result)
        
        print(f"  ✅ {task} task plotted")
    
    # Add overall title
    # fig.suptitle('Model Comparison Across Tasks', fontsize=20, weight='bold', y=0.95)
    
    # Save figure (PDF only)
    os.makedirs('../../results/figures/publication', exist_ok=True)
    output_file = '../../results/figures/publication/figure3_model_comparison.pdf'
    
    plt.savefig(output_file, bbox_inches='tight')
    print(f"  ✅ Saved: {output_file}")
    
    plt.close()

def create_simple_summary_plot(all_task_data):
    """
    创建补充图：figureS1_summary
    """
    print("\n" + "=" * 80)
    print("Generating supplementary summary plot")
    print("=" * 80)
    
    # Combine all task data
    all_combined = []
    for task in ['Grid', 'Gabor', 'Brightness']:
        task_data = all_task_data[task]['aic_summary'].copy()
        task_data.insert(0, 'task', task)
        all_combined.append(task_data)
    
    all_data = pd.concat(all_combined, ignore_index=True)
    
    # Create simple bar plot
    fig, axes = plt.subplots(1, 3, figsize=(15, 5))
    tasks = ['Grid', 'Gabor', 'Brightness']
    colors = ['#D62728', '#1F77B4', '#2CA02C']
    
    for ax, task, color in zip(axes, tasks, colors):
        task_data = all_data[all_data['task'] == task].sort_values('mean_AIC', ascending=True)
        
        models = task_data['model'].values
        aic_values = task_data['mean_AIC'].values
        
        y_pos = np.arange(len(models))
        ax.barh(y_pos, aic_values, color=color, alpha=0.7, edgecolor='black', linewidth=0.5)
        ax.set_yticks(y_pos)
        ax.set_yticklabels(models, fontsize=10)
        ax.set_xlabel('Mean AIC', fontsize=11)
        ax.set_title(f'{task} Task', fontsize=12, weight='bold')
        ax.set_xlim(0, max(aic_values) * 1.1)
        ax.grid(axis='x', alpha=0.3)
        ax.spines['top'].set_visible(False)
        ax.spines['right'].set_visible(False)
    
    plt.tight_layout()
    os.makedirs('../../results/figures/supplementary', exist_ok=True)
    plt.savefig('../../results/figures/supplementary/figureS1_summary.png', dpi=300, bbox_inches='tight')
    print("  ✅ Saved: ../results/figures/supplementary/figureS1_summary.png")
    plt.close()

def main():
    """主函数：一体化分析流程"""
    print("=" * 80)
    print("Integrated VLM Metacognition Analysis and Plotting System")
    print("一体化脚本：从拟合数据到图表生成")
    print("=" * 80)
    print(f"开始时间: {datetime.now()}")
    
    try:
        # 1. 读取现有的拟合数据
        print("\n1. Loading existing fitted data...")
        fits_df = pd.read_csv('../../data/model_fitting/vlm_selfreport_fits.csv')
        bootstrap_df = pd.read_csv('../../data/model_fitting/vlm_selfreport_bootstrap.csv')
        
        print(f"   - 模型拟合结果: {len(fits_df)} 行")
        print(f"   - Bootstrap结果: {len(bootstrap_df)} 行")
        print(f"   - 任务: {fits_df['task'].unique()}")
        print(f"   - VLM模型: {fits_df['vlm'].unique()}")
        print(f"   - 认知模型: {fits_df['model'].unique()}")
        
        # 2. 准备图表数据
        print("\n2. Preparing figure data...")
        tasks = ['Grid', 'Gabor', 'Brightness']
        all_task_data = {}
        
        os.makedirs('../../data/figure_data', exist_ok=True)
        
        for task in tasks:
            print(f"\n   处理 {task} 任务...")
            
            # 计算所有指标
            print(f"   - 计算AIC汇总...")
            aic_summary = prepare_aic_summary(fits_df, task)
            
            print(f"   - 计算Win rate汇总...")
            winrate_summary = prepare_winrate_summary(bootstrap_df, task)
            
            print(f"   - 计算超越概率 p_exc...")
            pexc_result = calculate_pexc_for_task(fits_df, task)
            
            # 合并所有指标
            print(f"   - 合并所有指标...")
            combined = aic_summary.merge(winrate_summary, on='model', how='outer')
            combined = combined.merge(pexc_result, on='model', how='outer')
            
            # 存储数据供后续使用
            all_task_data[task] = {
                'aic_summary': aic_summary,
                'winrate_summary': winrate_summary,
                'pexc_result': pexc_result,
                'combined': combined
            }
            
            # 显示摘要
            print(f"\n   {task} 任务前3名模型:")
            print(f"   {'排名':<5} {'模型':<10} {'ΣΔAIC':<12} {'p_model':<12} {'p_exc':<12}")
            print(f"   {'-'*60}")
            top3_aic = aic_summary.sort_values('sum_delta_AIC').head(3)
            for idx, row in top3_aic.iterrows():
                model = row['model']
                pm = pexc_result[pexc_result['model'] == model]['p_model'].values
                pm = pm[0] if len(pm) > 0 else 0
                pe = pexc_result[pexc_result['model'] == model]['p_exc'].values
                pe = pe[0] if len(pe) > 0 else 0
                print(f"   {idx+1:<5} {model:<10} {row['sum_delta_AIC']:<12.2f} {pm:<12.3f} {pe:<12.3f}")
        
        # 保存汇总数据为figure3_data.csv
        print("\n3. 创建figure3_data.csv...")
        all_combined = []
        for task in tasks:
            task_data = all_task_data[task]['combined'].copy()
            task_data.insert(0, 'task', task)
            all_combined.append(task_data)
        
        full_summary = pd.concat(all_combined, ignore_index=True)
        full_summary.to_csv('../../data/figure_data/figure3_data.csv', index=False)
        print("   ✅ 保存: figure3_data.csv")
        
        # 3. 生成图表
        print("\n4. Generating figures...")
        create_publication_figure(all_task_data)
        create_simple_summary_plot(all_task_data)
        
        print(f"\n结束时间: {datetime.now()}")
        print("✅ 所有分析完成！")
        
        print("\n" + "=" * 80)
        print("生成的文件:")
        print("  数据文件:")
        print("    - figure3_data.csv (所有指标汇总)")
        print("  图表文件:")
        print("    - figure3_model_comparison.pdf (主图)")
        print("    - figureS1_summary.png (补充图)")
        print("=" * 80)
        
    except Exception as e:
        print(f"❌ 分析失败: {str(e)}")
        import traceback
        traceback.print_exc()

if __name__ == "__main__":
    main()
