#!/usr/bin/env python3
"""
Table 3: 详细的方法比较（包含每个任务和每个模型的排名）
用于在 Overleaf 中添加两个框标注
"""

import pandas as pd
import numpy as np
import os

def generate_table3_detailed():
    """生成详细的 Table 3，包含每个任务下各模型的排名"""
    print("=" * 60)
    print("生成详细的 Table 3")
    print("=" * 60)
    
    # 读取 figure data
    figure3_data = pd.read_csv('../../data/figure_data/figure3_data.csv')
    figure4_data = pd.read_csv('../../data/figure_data/figure4_data.csv')
    
    print(f"\n读取 Figure 数据:")
    print(f"  - Figure3 (Self-report): {len(figure3_data)} 行")
    print(f"  - Figure4 (Logits-based): {len(figure4_data)} 行")
    
    # 为每个任务和方法创建排名
    all_rows = []
    
    tasks = ['Grid', 'Gabor', 'Brightness']
    
    for task in tasks:
        print(f"\n处理 {task} 任务...")
        
        # Self-report 数据
        f3_task = figure3_data[figure3_data['task'] == task].copy()
        f3_task = f3_task.sort_values('sum_delta_AIC')
        f3_task['rank'] = range(1, len(f3_task) + 1)
        
        # Logits-based 数据
        f4_task = figure4_data[figure4_data['task'] == task].copy()
        f4_task = f4_task.sort_values('sum_delta_AIC')
        f4_task['rank'] = range(1, len(f4_task) + 1)
        
        # 合并数据
        for _, row in f3_task.iterrows():
            all_rows.append({
                'Task': task,
                'Method': 'Self-report',
                'Model': row['model'],
                'Rank': row['rank'],
                'sum_delta_AIC': row['sum_delta_AIC'],
                'p_model': row['p_model'],
                'p_exc': row['p_exc']
            })
        
        for _, row in f4_task.iterrows():
            all_rows.append({
                'Task': task,
                'Method': 'Logits-based',
                'Model': row['model'],
                'Rank': row['rank'],
                'sum_delta_AIC': row['sum_delta_AIC'],
                'p_model': row['p_model'],
                'p_exc': row['p_exc']
            })
    
    # 创建详细表格
    detailed_df = pd.DataFrame(all_rows)
    
    # 创建更易读的格式：每个任务每个方法一行，列出前3名的模型
    summary_rows = []
    
    for task in tasks:
        for method in ['Self-report', 'Logits-based']:
            method_data = detailed_df[(detailed_df['Task'] == task) & 
                                     (detailed_df['Method'] == method)].copy()
            method_data = method_data.sort_values('Rank')
            
            # 获取前3名模型
            top3 = method_data.head(3)
            
            # 检查是否有多个模型为 rank=1
            rank1_models = method_data[method_data['Rank'] == 1]['Model'].tolist()
            
            # 创建模型排名字符串
            model_ranks = []
            for idx, row in top3.iterrows():
                rank_str = f"{row['Model']}"
                if row['Rank'] > 1:
                    rank_str += f" (rank {int(row['Rank'])})"
                model_ranks.append(rank_str)
            
            models_str = ", ".join(model_ranks)
            
            # 计算主流模型（基于 p_model > 0.2 或者 rank <= 2）
            dominant_models = []
            for idx, row in method_data.iterrows():
                if row['p_model'] > 0.2 or row['Rank'] <= 2:
                    dominant_models.append(row['Model'])
            
            summary_rows.append({
                'Task': task if summary_rows.count({"Task": task}) == 0 else "",
                'Method': method,
                'Top_3_Models': models_str,
                'Dominant_Models': ", ".join(dominant_models) if dominant_models else "None",
                'Best_Model_AIC': f"{top3.iloc[0]['sum_delta_AIC']:.2f}",
                'Best_Model_p_model': f"{top3.iloc[0]['p_model']:.3f}"
            })
    
    summary_df = pd.DataFrame(summary_rows)
    
    # 保存详细数据
    os.makedirs('../../results/tables', exist_ok=True)
    detailed_df.to_csv('../../results/tables/table3_detailed_comparison.csv', index=False)
    summary_df.to_csv('../../results/tables/table3_summary.csv', index=False)
    
    print(f"\n✅ 详细 Table 3 生成完成:")
    print(f"   - ../../results/tables/table3_detailed_comparison.csv")
    print(f"   - ../../results/tables/table3_summary.csv")
    
    # 打印摘要，用于 Overleaf
    print("\n" + "=" * 60)
    print("用于 Overleaf 的标注信息：")
    print("=" * 60)
    print("\n框1: Self-report Confidence 方法")
    print("  - PE 和 BCH 在 Grid 和 Gabor 任务中占主导地位")
    sr_pe_bch_tasks = []
    for task in tasks:
        task_data = detailed_df[(detailed_df['Method'] == 'Self-report') & 
                               (detailed_df['Task'] == task)]
        top_models = task_data[task_data['Rank'] <= 2]['Model'].tolist()
        if 'PE' in top_models or 'BCH' in top_models:
            sr_pe_bch_tasks.append(task)
    print(f"  - 在任务 {', '.join(sr_pe_bch_tasks)} 中显示")
    
    print("\n框2: Logits-based Confidence 方法")
    print("  - LogN 和 SDT 在不同任务中占主导地位")
    log_ln_dt_tasks = []
    for task in tasks:
        task_data = detailed_df[(detailed_df['Method'] == 'Logits-based') & 
                               (detailed_df['Task'] == task)]
        top_models = task_data[task_data['Rank'] <= 2]['Model'].tolist()
        if 'LogN' in top_models or 'SDT' in top_models:
            log_ln_dt_tasks.append(task)
    print(f"  - 在任务 {', '.join(log_ln_dt_tasks)} 中显示")
    
    return detailed_df, summary_df

if __name__ == "__main__":
    generate_table3_detailed()


