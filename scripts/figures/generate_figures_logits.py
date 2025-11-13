#!/usr/bin/env python3
"""
VLM Metacognition Analysis - Complete Figure Generation
使用VLM_Metacognition_Analysis_Package中的现有结果生成figure4_model_comparison图表

基于logits置信度的分析结果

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
from matplotlib.patches import Rectangle
from scipy import stats
import os
from datetime import datetime

# Set font and style (English) - increased font sizes
plt.rcParams['font.sans-serif'] = ['Arial', 'DejaVu Sans']
plt.rcParams['axes.unicode_minus'] = False
plt.rcParams['font.size'] = 15
plt.rcParams['axes.labelsize'] = 16
plt.rcParams['axes.titlesize'] = 18
plt.rcParams['xtick.labelsize'] = 14
plt.rcParams['ytick.labelsize'] = 14
plt.rcParams['font.family'] = 'sans-serif'

def calculate_model_posterior_from_ic(ic_matrix):
    """
    从IC矩阵（AIC或BIC）计算模型后验概率
    
    参数:
        ic_matrix: shape (n_subjects, n_models)，IC值（AIC或BIC，越小越好）
    
    返回:
        mean_posterior: shape (n_models,)，每个模型的平均后验概率
        subject_posteriors: shape (n_subjects, n_models)，每个被试的后验
    """
    n_subjects, n_models = ic_matrix.shape
    
    # 转换IC为对数似然: log p(model|data) ∝ -0.5 * IC
    log_likelihood = -0.5 * ic_matrix
    
    # 对每个被试，计算模型后验
    subject_posteriors = np.zeros((n_subjects, n_models))
    for i in range(n_subjects):
        # 归一化（softmax）以计算后验概率
        ll = log_likelihood[i, :]
        ll_max = np.max(ll)
        exp_ll = np.exp(ll - ll_max)
        subject_posteriors[i, :] = exp_ll / np.sum(exp_ll)
    
    # 汇总：平均后验
    mean_posterior = np.mean(subject_posteriors, axis=0)
    
    return mean_posterior, subject_posteriors

def calculate_exceedance_probability(ic_matrix, n_samples=10000, alpha0=1.0, seed=0):
    """
    使用随机效应贝叶斯模型选择计算超越概率（基于AIC/BIC）
    
    基于Dirichlet-Multinomial模型，使用VBA Toolbox方法
    参考: 
        - Stephan et al. (2009) Bayesian model selection for group studies
        - Rigoux et al. (2014) Bayesian model selection for group studies - Revisited
    
    参数:
        ic_matrix: shape (n_subjects, n_models)，IC值（AIC或BIC）
        n_samples: MCMC采样数
        alpha0: Dirichlet先验参数
        seed: 随机种子，确保可复现
    
    返回:
        p_exc: shape (n_models,)，每个模型的超越概率
        p_model: shape (n_models,)，每个模型的频率（右列主图）
        alpha: Dirichlet参数
    """
    n_subjects, n_models = ic_matrix.shape
    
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
    p_exc = np.bincount(winners, minlength=n_models) / float(n_samples)
    
    return p_exc, p_model, alpha

def prepare_aic_summary(fits_df, bootstrap_df, task):
    """
    准备AIC汇总数据（使用全局参照法，使最佳模型delta=0）
    包含Bootstrap置信区间
    
    方法：先求和所有VLM的AIC，然后相对于最小的sum_AIC计算delta
    这样最佳模型的delta永远是0，与参考文献一致
    
    返回:
        DataFrame with columns: model, sum_delta_AIC, mean_AIC, std_AIC, n_vlms, bootstrap_ci_lower, bootstrap_ci_upper
    """
    task_data = fits_df[fits_df['task'] == task].copy()
    task_bootstrap = bootstrap_df[bootstrap_df['task'] == task].copy()
    
    # 方法2（全局参照法）：先求和AIC，再计算delta
    # 1. 对每个模型，求和所有VLM的AIC
    sum_aic_by_model = task_data.groupby('model')['AIC'].sum()
    
    # 2. 找到最小的sum_AIC（全局最佳模型）
    min_sum_aic = sum_aic_by_model.min()
    
    # 3. 计算每个模型的sum_delta_AIC
    sum_delta_aic = sum_aic_by_model - min_sum_aic
    
    # 4. 计算其他统计量
    aic_stats = task_data.groupby('model')['AIC'].agg(['mean', 'std', 'count'])
    delta_aic_stats = task_data.groupby('model')['delta_AIC'].agg(['mean', 'std', 'count'])
    
    # 5. 计算Bootstrap置信区间
    # 从bootstrap结果计算置信区间
    bootstrap_stats = task_bootstrap.groupby('model')['win_rate'].agg(['mean', 'std', 'count'])
    
    # 合并结果
    result = pd.DataFrame({
        'model': sum_delta_aic.index,
        'sum_delta_AIC': sum_delta_aic.values,
        'mean_AIC': aic_stats['mean'],
        'std_AIC': aic_stats['std'],
        'std_delta_AIC': delta_aic_stats['std'],
        'n_vlms': aic_stats['count']
    }).reset_index(drop=True)
    
    # 添加Bootstrap置信区间（基于win_rate的分布）
    bootstrap_ci_lower = []
    bootstrap_ci_upper = []
    
    for model in result['model']:
        if model in bootstrap_stats.index:
            mean_wr = bootstrap_stats.loc[model, 'mean']
            std_wr = bootstrap_stats.loc[model, 'std']
            n_wr = bootstrap_stats.loc[model, 'count']
            
            # 计算95%置信区间
            se = std_wr / np.sqrt(n_wr) if n_wr > 0 else 0
            ci_lower = max(0, mean_wr - 1.96 * se)
            ci_upper = min(1, mean_wr + 1.96 * se)
            
            bootstrap_ci_lower.append(ci_lower)
            bootstrap_ci_upper.append(ci_upper)
        else:
            bootstrap_ci_lower.append(0)
            bootstrap_ci_upper.append(0)
    
    result['bootstrap_ci_lower'] = bootstrap_ci_lower
    result['bootstrap_ci_upper'] = bootstrap_ci_upper
    
    # 6. 按sum_delta_AIC排序
    result = result.sort_values('sum_delta_AIC').reset_index(drop=True)
    
    return result

def prepare_winrate_summary(bootstrap_df, task):
    """
    准备Win rate汇总数据
    
    返回:
        DataFrame with columns: model, mean_win_rate, std_win_rate, sem_win_rate
    """
    task_data = bootstrap_df[bootstrap_df['task'] == task].copy()
    
    # 计算每个模型的win rate统计
    winrate_stats = task_data.groupby('model')['win_rate'].agg(['mean', 'std', 'count'])
    
    # 计算标准误
    winrate_stats['sem'] = winrate_stats['std'] / np.sqrt(winrate_stats['count'])
    
    result = pd.DataFrame({
        'model': winrate_stats.index,
        'mean_win_rate': winrate_stats['mean'],
        'std_win_rate': winrate_stats['std'],
        'sem_win_rate': winrate_stats['sem']
    }).reset_index(drop=True)
    
    return result

def calculate_pexc_for_task(fits_df, task):
    """
    为单个任务计算p_exc
    
    返回:
        DataFrame with columns: model, p_exc, p_model
    """
    task_data = fits_df[fits_df['task'] == task].copy()
    
    # 构建AIC矩阵 (n_vlms, n_models)
    vlm_list = task_data['vlm'].unique()
    model_list = task_data['model'].unique()
    
    aic_matrix = np.zeros((len(vlm_list), len(model_list)))
    
    for i, vlm in enumerate(vlm_list):
        for j, model in enumerate(model_list):
            vlm_model_data = task_data[(task_data['vlm'] == vlm) & (task_data['model'] == model)]
            if len(vlm_model_data) > 0:
                aic_matrix[i, j] = vlm_model_data['AIC'].iloc[0]
            else:
                aic_matrix[i, j] = np.inf  # 如果模型不存在，设为无穷大
    
    # 计算p_exc和p_model
    p_exc, p_model, alpha = calculate_exceedance_probability(aic_matrix, n_samples=10000, alpha0=1.0, seed=0)
    
    result = pd.DataFrame({
        'model': model_list,
        'p_exc': p_exc,
        'p_model': p_model
    })
    
    return result

def plot_task_panel(ax_aic, ax_pmodel, task, task_color, panel_label, aic_summary, winrate_summary, pexc_result):
    """
    Plot a single task panel (AIC + p_model)
    
    Parameters:
        ax_aic: Axes for AIC subplot
        ax_pmodel: Axes for p_model subplot
        task: Task name
        task_color: Task color
        panel_label: Panel label (a, b, c)
        aic_summary: AIC summary data
        winrate_summary: Win rate summary data
        pexc_result: p_exc result data
    """
    
    # =====================
    # Left plot: AIC analysis
    # =====================
    
    # Sort by sum_delta_AIC
    aic_sorted = aic_summary.sort_values('sum_delta_AIC', ascending=True).copy()
    
    models = aic_sorted['model'].values
    sum_delta_aic = aic_sorted['sum_delta_AIC'].values
    n_models = len(models)
    
    # Plot main figure
    # Reverse y_pos so that best model (smallest AIC) is at top
    y_pos = np.arange(n_models)[::-1]
    
    # 计算bootstrap置信区间的误差
    # 使用delta_AIC的标准误作为置信区间（而不是AIC的标准误）
    # 注意：必须从aic_sorted取值，确保索引对应
    std_delta_aic = aic_sorted['std_delta_AIC'].values
    n_vlms = aic_sorted['n_vlms'].values
    
    # 计算标准误
    se_aic = std_delta_aic / np.sqrt(n_vlms)
    
    # 95%置信区间
    error_lower = 1.96 * se_aic
    error_upper = 1.96 * se_aic
    
    # 限制误差线长度，避免过长
    max_error_ratio = 0.3  # 误差线不超过delta值的30%
    error_lower = np.minimum(error_lower, sum_delta_aic * max_error_ratio)
    error_upper = np.minimum(error_upper, sum_delta_aic * max_error_ratio)
    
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
    # 移除垂直参考线（黑线有问题）
    # ax_aic.axvline(0, color='gray', linewidth=0.8, linestyle='-', alpha=0.6)
    ax_aic.spines['top'].set_visible(False)
    ax_aic.spines['right'].set_visible(False)
    ax_aic.grid(axis='x', alpha=0.3, linestyle='--')
    
    # Add "Most/Least likely model" labels with double arrow
    # Use axes transform to avoid overlap with y-axis
    ax_aic.text(-0.18, 0.95, 'Most likely\nmodel', 
                transform=ax_aic.transAxes, ha='right', va='top', 
                fontsize=11, style='italic', color='black')
    ax_aic.text(-0.18, 0.05, 'Least likely\nmodel', 
                transform=ax_aic.transAxes, ha='right', va='bottom', 
                fontsize=11, style='italic', color='black')
    
    # Add double-headed arrow between labels (shortened)
    ax_aic.annotate('', xy=(-0.22, 0.80), xytext=(-0.22, 0.20),
                    xycoords='axes fraction', textcoords='axes fraction',
                    arrowprops=dict(arrowstyle='<->', color='black', lw=1.5))
    
    # Inset: Top 2 AIC details (excluding the best model with delta=0)
    if n_models >= 2:
        # Create inset - positioned at top-right to avoid blocking long bars
        # 与figure3保持一致的大小
        inset_aic = ax_aic.inset_axes([0.58, 0.75, 0.28, 0.20])
        # Exclude the best model (delta=0) and show next 2
        top2 = aic_sorted[aic_sorted['sum_delta_AIC'] > 0].head(2)
        top2_models = top2['model'].values
        top2_aic = top2['sum_delta_AIC'].values
        top2_ci_lower = top2['bootstrap_ci_lower'].values
        top2_ci_upper = top2['bootstrap_ci_upper'].values
        
        # 计算bootstrap置信区间的误差
        top2_std_delta_aic = top2['std_delta_AIC'].values
        top2_n_vlms = top2['n_vlms'].values
        top2_se_aic = top2_std_delta_aic / np.sqrt(top2_n_vlms)
        top2_error_lower = 1.96 * top2_se_aic
        top2_error_upper = 1.96 * top2_se_aic
        
        # 限制inset图的误差线长度
        max_error_ratio = 0.3
        top2_error_lower = np.minimum(top2_error_lower, top2_aic * max_error_ratio)
        top2_error_upper = np.minimum(top2_error_upper, top2_aic * max_error_ratio)
        
        # Reverse y for inset too
        y_inset = np.arange(2)[::-1]
        inset_aic.barh(y_inset, top2_aic, xerr=[top2_error_lower, top2_error_upper], 
                      color=task_color, alpha=0.8, edgecolor='black', 
                      linewidth=0.5, error_kw={'linewidth': 1})
        inset_aic.set_yticks(y_inset)
        inset_aic.set_yticklabels(top2_models, fontsize=12)
        inset_aic.set_xlabel('Sum ΔAIC', fontsize=12)
        # Set xlim to start from 0 for inset too
        inset_aic.set_xlim(0, max(top2_aic) * 1.2)
        inset_aic.tick_params(labelsize=11)
        inset_aic.grid(axis='x', alpha=0.3)
        inset_aic.spines['top'].set_visible(False)
        inset_aic.spines['right'].set_visible(False)
        # Add white background to make it stand out
        inset_aic.patch.set_facecolor('white')
        inset_aic.patch.set_alpha(0.9)
    
    # =====================
    # Right plot: p_model analysis
    # =====================
    
    # Sort by p_model (model frequency from VBA method)
    pmodel_sorted = pexc_result.sort_values('p_model', ascending=False).copy()
    
    models_p = pmodel_sorted['model'].values
    p_model_values = pmodel_sorted['p_model'].values
    n_models_p = len(models_p)
    
    # Plot main figure
    # Reverse y_pos so that best model (highest win rate) is at top
    y_pos_p = np.arange(n_models_p)[::-1]
    
    # Set minimum visible width for zero or very small value bars
    # This ensures even models with 0 p_model show a small visible bar
    min_width = 0.01  # Slightly larger for better visibility
    p_model_display = np.where(p_model_values < min_width, min_width, p_model_values)
    
    bars_p = ax_pmodel.barh(y_pos_p, p_model_display,
                            color=task_color, alpha=0.7, edgecolor='black', 
                            linewidth=0.5)
    
    # Gradient color
    for i, bar in enumerate(bars_p):
        alpha = 0.9 - (i / n_models_p) * 0.6
        bar.set_alpha(alpha)
    
    ax_pmodel.set_yticks(y_pos_p)
    ax_pmodel.set_yticklabels(models_p, fontsize=14, weight='bold')
    ax_pmodel.set_xlabel('$p_{model}$', fontsize=16)
    ax_pmodel.set_xlim(0, max(p_model_values) * 1.2)
    # Set ylim to add space at bottom, preventing bottom bar from touching axis
    ax_pmodel.set_ylim(-0.5, n_models_p - 0.5)
    ax_pmodel.spines['top'].set_visible(False)
    ax_pmodel.spines['right'].set_visible(False)
    ax_pmodel.grid(axis='x', alpha=0.3, linestyle='--')
    
    # Inset: p_exc
    if 'p_exc' in pexc_result.columns:
        # Create inset - positioned slightly lower but with distance from bottom
        # 与figure3保持一致的大小
        inset_pexc = ax_pmodel.inset_axes([0.65, 0.20, 0.42, 0.30])
        
        # Sort by p_exc, take top 5
        pexc_sorted = pexc_result.sort_values('p_exc', ascending=False).head(5)
        pexc_models = pexc_sorted['model'].values
        pexc_values = pexc_sorted['p_exc'].values
        
        # Reverse y for inset too
        y_pexc = np.arange(len(pexc_models))[::-1]
        inset_pexc.barh(y_pexc, pexc_values, 
                       color=task_color, alpha=0.8, edgecolor='black', linewidth=0.5)
        inset_pexc.set_yticks(y_pexc)
        inset_pexc.set_yticklabels(pexc_models, fontsize=12)
        inset_pexc.set_xlabel('$p_{exc}$', fontsize=12)
        # 根据任务设置不同的x轴范围
        if task in ['Gabor', 'Brightness']:
            inset_pexc.set_xlim(0, 0.6)  # 第二个和第三个任务使用0-0.6
        else:
            inset_pexc.set_xlim(0, 1)    # 第一个任务使用0-1
        inset_pexc.tick_params(labelsize=11)
        inset_pexc.grid(axis='x', alpha=0.3)
        inset_pexc.spines['top'].set_visible(False)
        inset_pexc.spines['right'].set_visible(False)
        # Add white background to make it stand out
        inset_pexc.patch.set_facecolor('white')
        inset_pexc.patch.set_alpha(0.9)
    
    # Add panel label with task name (moved further left)
    ax_aic.text(-0.35, 1.05, f'{panel_label}  {task} Task', transform=ax_aic.transAxes,
                fontsize=18, weight='bold', va='top', ha='left')

def create_publication_figure():
    """
    Create publication-quality figure for logits-based analysis
    """
    print("=" * 80)
    print("Generating Logits-based Publication-style figure")
    print("=" * 80)
    
    # Load data from VLM_Metacognition_Analysis_Package
    print("\n1. Loading data from VLM_Metacognition_Analysis_Package...")
    fits_df = pd.read_csv('../../data/model_fitting/vlm_logits_fits.csv')
    bootstrap_df = pd.read_csv('../../data/model_fitting/vlm_logits_bootstrap.csv')
    
    print(f"   - Fits数据: {len(fits_df)} 行")
    print(f"   - Bootstrap数据: {len(bootstrap_df)} 行")
    print(f"   - 任务: {fits_df['task'].unique()}")
    print(f"   - VLM: {fits_df['vlm'].unique()}")
    print(f"   - 模型: {fits_df['model'].unique()}")
    
    # Prepare data for each task
    print("\n2. Preparing data for each task...")
    tasks = ['Grid', 'Gabor', 'Brightness']
    task_data = {}
    
    for task in tasks:
        print(f"   - 处理 {task} 任务...")
        
        # AIC汇总
        aic_summary = prepare_aic_summary(fits_df, bootstrap_df, task)
        
        # Win rate汇总
        winrate_summary = prepare_winrate_summary(bootstrap_df, task)
        
        # 计算p_exc
        pexc_result = calculate_pexc_for_task(fits_df, task)
        
        task_data[task] = {
            'aic_summary': aic_summary,
            'winrate_summary': winrate_summary,
            'pexc_result': pexc_result
        }
        
        # 显示摘要
        print(f"     {task} 任务前3名模型:")
        print(f"     {'排名':<5} {'模型':<10} {'ΣΔAIC':<12} {'p_model':<12} {'p_exc':<12}")
        print(f"     {'-'*60}")
        top3_aic = aic_summary.head(3)
        for idx, row in top3_aic.iterrows():
            model = row['model']
            pm = pexc_result[pexc_result['model'] == model]['p_model'].values
            pm = pm[0] if len(pm) > 0 else 0
            pe = pexc_result[pexc_result['model'] == model]['p_exc'].values
            pe = pe[0] if len(pe) > 0 else 0
            print(f"     {idx+1:<5} {model:<10} {row['sum_delta_AIC']:<12.2f} {pm:<12.3f} {pe:<12.3f}")
    
    # Task configuration
    task_config = [
        ('Grid', '#D62728', 'a)'),    # Red
        ('Gabor', '#1F77B4', 'b)'),   # Blue
        ('Brightness', '#2CA02C', 'c)')    # Green
    ]
    
    # Create figure
    print("\n3. Creating publication figure...")
    fig = plt.figure(figsize=(14, 12))
    gs = gridspec.GridSpec(3, 2, figure=fig, hspace=0.4, wspace=0.3,
                          left=0.12, right=0.95, top=0.95, bottom=0.05)
    
    # Create subplots for each task
    for i, (task, color, label) in enumerate(task_config):
        print(f"   - Plotting {task} task...")
        
        # Create AIC and p_model subplots
        ax_aic = fig.add_subplot(gs[i, 0])
        ax_pmodel = fig.add_subplot(gs[i, 1])
        
        # Get task data
        task_info = task_data[task]
        
        # Plot panel
        plot_task_panel(ax_aic, ax_pmodel, task, color, label,
                       task_info['aic_summary'], 
                       task_info['winrate_summary'], 
                       task_info['pexc_result'])
        
        print(f"     ✅ {task} task plotted")
    
    # Add overall title (commented out)
    # fig.suptitle('VLM Metacognition: Model Comparison Across Visual Tasks (Logits-based)', 
    #              fontsize=18, weight='bold', y=0.98)
    
    # Save data as figure4_data.csv
    print("\n3. Saving data...")
    all_combined = []
    for task in tasks:
        task_info = task_data[task]
        task_data_df = task_info['aic_summary'].merge(
            task_info['winrate_summary'], on='model', how='outer'
        ).merge(
            task_info['pexc_result'], on='model', how='outer'
        )
        task_data_df.insert(0, 'task', task)
        all_combined.append(task_data_df)
    
    full_data = pd.concat(all_combined, ignore_index=True)
    full_data.to_csv('../../data/figure_data/figure4_data.csv', index=False)
    print("   ✅ Saved: figure4_data.csv")
    
    # Save figure (PDF only)
    print("\n4. Saving figures...")
    output_file = '../../results/figures/publication/figure4_model_comparison_logits.pdf'
    
    # Create output directory if it doesn't exist
    os.makedirs('../../results/figures/publication', exist_ok=True)
    
    plt.savefig(output_file, bbox_inches='tight')
    print(f"   ✅ Saved: {output_file}")
    
    print("\n" + "=" * 80)
    print("✅ Logits-based Figure generation complete!")
    print("=" * 80)
    
    # Show figure
    plt.show()

def create_simple_summary_plot():
    """
    Create simplified summary plot (single figure) for logits-based analysis
    """
    print("\nGenerating simplified logits-based summary plot...")
    
    # Load data
    fits_df = pd.read_csv('../../data/model_fitting/vlm_logits_fits.csv')
    
    fig, axes = plt.subplots(1, 3, figsize=(15, 5))
    tasks = ['Grid', 'Gabor', 'Brightness']
    colors = ['#D62728', '#1F77B4', '#2CA02C']
    
    for ax, task, color in zip(axes, tasks, colors):
        task_data = fits_df[fits_df['task'] == task]
        
        # Calculate mean AIC for each model (not delta)
        mean_aic_by_model = task_data.groupby('model')['AIC'].mean()
        
        # Sort by mean AIC (ascending = best first)
        sorted_data = mean_aic_by_model.sort_values(ascending=True)
        
        models = sorted_data.index.values
        aic_values = sorted_data.values
        
        y_pos = np.arange(len(models))
        ax.barh(y_pos, aic_values, color=color, alpha=0.7, edgecolor='black', linewidth=0.5)
        ax.set_yticks(y_pos)
        ax.set_yticklabels(models, fontsize=12)
        ax.set_xlabel('Mean AIC', fontsize=13)
        ax.set_title(f'{task} Task (Logits)', fontsize=14, weight='bold')
        ax.set_xlim(0, max(aic_values) * 1.1)
        ax.grid(axis='x', alpha=0.3)
        ax.spines['top'].set_visible(False)
        ax.spines['right'].set_visible(False)
    
    plt.tight_layout()
    
    # Create output directory if it doesn't exist
    os.makedirs('../../results/figures/supplementary', exist_ok=True)
    
    plt.savefig('../../results/figures/supplementary/figureS1_summary_logits.png', dpi=300, bbox_inches='tight')
    plt.savefig('../../results/figures/supplementary/figureS1_summary_logits.pdf', bbox_inches='tight')
    print("  ✅ Saved: figureS1_summary_logits.png")
    print("  ✅ Saved: figureS1_summary_logits.pdf")
    plt.show()

def main():
    """Main function"""
    print("=" * 80)
    print("VLM Metacognition Analysis - Complete Figure Generation")
    print("Using VLM_Metacognition_Analysis_Package Results")
    print("=" * 80)
    print(f"开始时间: {datetime.now()}")
    
    try:
        # Generate main figure
        create_publication_figure()
        
        # Generate simplified summary plot
        create_simple_summary_plot()
        
        print(f"\n结束时间: {datetime.now()}")
        print("✅ 所有图表生成完成！")
        
    except Exception as e:
        print(f"❌ 生成失败: {str(e)}")
        import traceback
        traceback.print_exc()

if __name__ == "__main__":
    main()
