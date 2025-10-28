#!/usr/bin/env python3
"""
生成Rank图：展示每个任务中5个模型的排名
保持与figure3/figure4相同的美工风格
"""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec

# 设置matplotlib参数
plt.rcParams['font.size'] = 14
plt.rcParams['axes.titlesize'] = 16
plt.rcParams['axes.labelsize'] = 14
plt.rcParams['xtick.labelsize'] = 12
plt.rcParams['ytick.labelsize'] = 12
plt.rcParams['legend.fontsize'] = 12
plt.rcParams['figure.titlesize'] = 18

def plot_task_rank_panel(ax, task, task_color, panel_label, rank_data):
    """
    绘制单个任务的rank面板
    
    Parameters:
        ax: Axes对象
        task: 任务名称
        task_color: 任务颜色
        panel_label: 面板标签 (a, b, c)
        rank_data: 排名数据 (DataFrame with model, rank columns)
    """
    # 按rank排序（rank越小越好）
    rank_sorted = rank_data.sort_values('rank', ascending=True).copy()
    
    models = rank_sorted['model'].values
    ranks = rank_sorted['rank'].values
    n_models = len(models)
    
    # Reverse y_pos so that best model (rank=1) is at top
    y_pos = np.arange(n_models)[::-1]
    
    # 绘制bar图 - 保持实际rank值显示
    bars = ax.barh(y_pos, ranks,
                   color=task_color, alpha=0.7, edgecolor='black', 
                   linewidth=0.5)
    
    # Gradient color (dark to light)
    for i, bar in enumerate(bars):
        alpha = 0.9 - (i / n_models) * 0.6  # From 0.9 to 0.3
        bar.set_alpha(alpha)
    
    ax.set_yticks(y_pos)
    ax.set_yticklabels(models, fontsize=14, weight='bold')
    ax.set_xlabel('Rank', fontsize=16)
    # X轴设置：恢复之前的设置
    ax.set_xlim(0, 5.5)
    ax.set_xticks([1, 2, 3, 4, 5])
    ax.spines['top'].set_visible(False)
    ax.spines['right'].set_visible(False)
    ax.grid(axis='x', alpha=0.3, linestyle='--')
    
    # Add panel label with task name
    ax.text(-0.35, 1.05, f'{panel_label}  {task} Task', transform=ax.transAxes, 
            fontsize=18, weight='bold', va='top', ha='left')

def create_rank_figure():
    """生成rank图"""
    print("=" * 80)
    print("生成 Rank 图")
    print("=" * 80)
    
    # 读取数据
    print("\n1. 读取数据...")
    # 合并figure3和figure4的数据
    figure3_data = pd.read_csv('../../data/figure_data/figure3_data.csv')
    figure4_data = pd.read_csv('../../data/figure_data/figure4_data.csv')
    
    figure3_data['data_type'] = 'Self-report'
    figure4_data['data_type'] = 'Logits'
    
    combined_df = pd.concat([figure3_data, figure4_data], ignore_index=True)
    print(f"   数据形状: {combined_df.shape}")
    print(f"   数据来源: {combined_df['data_type'].unique()}")
    
    # 对每个data_type和task计算排名
    print("\n2. 计算排名...")
    
    rank_data_list = []
    
    for data_type in ['Self-report', 'Logits']:
        print(f"\n   处理 {data_type} 数据...")
        data_subset = combined_df[combined_df['data_type'] == data_type].copy()
        
        for task in ['Grid', 'Gabor', 'Brightness']:
            task_data = data_subset[data_subset['task'] == task].copy()
            
            # 根据 sum_delta_AIC 计算排名（越小越好）
            task_data['rank'] = task_data['sum_delta_AIC'].rank(method='min').astype(int)
            
            # 保存排名数据
            rank_info = task_data[['task', 'model', 'sum_delta_AIC', 'rank']].copy()
            rank_info['data_type'] = data_type
            rank_data_list.append(rank_info)
            
            print(f"     {task} 任务排名:")
            print(f"       {task_data.sort_values('rank')[['model', 'sum_delta_AIC', 'rank']].to_string(index=False)}")
    
    # 合并所有排名数据
    all_ranks = pd.concat(rank_data_list, ignore_index=True)
    
    # 分别保存figure5和figure6的数据
    logits_rank = all_ranks[all_ranks['data_type'] == 'Logits'].copy()
    logits_rank.to_csv('../../data/figure_data/figure5_data.csv', index=False)
    print(f"\n   ✅ figure5_data.csv 已保存: {len(logits_rank)} 行")
    
    selfreport_rank = all_ranks[all_ranks['data_type'] == 'Self-report'].copy()
    selfreport_rank.to_csv('../../data/figure_data/figure6_data.csv', index=False)
    print(f"   ✅ figure6_data.csv 已保存: {len(selfreport_rank)} 行")
    
    # 3. 创建图表
    print("\n3. 创建图表...")
    
    for data_type in ['Self-report', 'Logits']:
        print(f"\n   生成 {data_type} 图表...")
        
        # 创建figure
        fig = plt.figure(figsize=(10, 9))
        gs = gridspec.GridSpec(3, 1, height_ratios=[1, 1, 1], 
                              hspace=0.25, wspace=0.3, 
                              left=0.18, right=0.95, top=0.95, bottom=0.08)
        
        tasks = ['Grid', 'Gabor', 'Brightness']
        colors = ['#D62728', '#1F77B4', '#2CA02C']
        labels = ['a', 'b', 'c']
        
        data_subset = combined_df[combined_df['data_type'] == data_type].copy()
        
        for i, (task, color, label) in enumerate(zip(tasks, colors, labels)):
            print(f"      绘制 {task} 任务...")
            
            # 获取该任务的数据
            task_data = data_subset[data_subset['task'] == task].copy()
            
            # 计算排名
            task_data['rank'] = task_data['sum_delta_AIC'].rank(method='min').astype(int)
            
            # 创建子图
            ax = fig.add_subplot(gs[i])
            
            # 绘制排名图
            plot_task_rank_panel(ax, task, color, label, task_data[['model', 'rank']])
            
            print(f"         ✅ {task} 任务完成")
        
        # 保存图表
        if data_type == 'Logits':
            output_file = f'../../results/figures/publication/figure5_figure_rank_logits.pdf'
        else:  # Self-report
            output_file = f'../../results/figures/publication/figure6_figure_rank_self_report.pdf'
        plt.savefig(output_file, bbox_inches='tight')
        print(f"\n   ✅ 图表已保存: {output_file}")
        plt.close()
    
    print("\n" + "=" * 80)
    print("✅ Rank图生成完成！")
    print("=" * 80)

if __name__ == "__main__":
    create_rank_figure()
