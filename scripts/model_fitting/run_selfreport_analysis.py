#!/usr/bin/env python3
"""
运行Self-report数据分析 - 完整分析
"""

import pandas as pd
import numpy as np
import sys
import os
from datetime import datetime

# 添加当前目录到Python路径
sys.path.append('.')

def run_selfreport_analysis():
    """运行Self-report数据分析"""
    
    print("=" * 80)
    print("VLM元认知模型拟合 - Self-report数据分析")
    print("=" * 80)
    print(f"开始时间: {datetime.now()}")
    
    try:
        # 导入修正版模块
        from vlm_metacog_fit_corrected import run_all_corrected
        
        # 加载数据
        print("\n1. 加载数据...")
        df = pd.read_csv('../../data/self_report/vlm_merged_models.csv')
        print(f"   数据形状: {df.shape}")
        print(f"   模型数量: {df['model'].nunique()}")
        print(f"   任务数量: {df['task'].nunique()}")
        print(f"   总试次数: {len(df)}")
        print(f"   唯一qid数: {df['qid'].nunique()}")
        
        # 检查数据质量
        print("\n2. 数据质量检查...")
        print(f"   缺失值: {df.isnull().sum().sum()}")
        print(f"   confidence范围: {df['confidence'].min()} - {df['confidence'].max()}")
        print(f"   pA范围: {df['pA'].min():.6f} - {df['pA'].max():.6f}")
        print(f"   pB范围: {df['pB'].min():.6f} - {df['pB'].max():.6f}")
        
        # 按模型和任务统计
        print("\n3. 数据分布统计...")
        for model in df['model'].unique():
            model_data = df[df['model'] == model]
            print(f"   {model}:")
            for task in model_data['task'].unique():
                task_data = model_data[model_data['task'] == task]
                print(f"     {task}: {len(task_data)} 个试次, {task_data['qid'].nunique()} 个唯一qid")
        
        # 运行完整分析
        print("\n4. 运行完整分析...")
        print("   这可能需要几分钟时间...")
        
        fits_df, boots_df = run_all_corrected(
            df, 
            n_boot=300,  # 300次Bootstrap
            seed=123, 
            save_prefix="vlm_selfreport",
            show_progress=True
        )
        
        print("   ✅ 分析完成！")
        
        # 保存结果
        print("\n5. 保存结果...")
        fits_df.to_csv('../../data/model_fitting/vlm_selfreport_fits.csv', index=False)
        boots_df.to_csv('../../data/model_fitting/vlm_selfreport_bootstrap.csv', index=False)
        print("   ✅ 结果已保存")
        
        # 分析结果
        print("\n6. 结果分析...")
        print(f"   拟合结果: {len(fits_df)} 行")
        print(f"   Bootstrap结果: {len(boots_df)} 行")
        
        # 显示最佳模型
        print("\n7. 最佳模型分析...")
        best_models = fits_df.groupby(['task', 'vlm']).first().reset_index()
        
        print("   各任务-模型组合的最佳模型:")
        for (task, vlm), group in best_models.groupby(['task', 'vlm']):
            best_model = group.iloc[0]
            print(f"     {vlm} - {task}: {best_model['model']} (AIC={best_model['AIC']:.2f})")
        
        # 统计模型胜率
        print("\n8. 模型胜率统计...")
        model_wins = fits_df.groupby('model').size()
        model_proportions = model_wins / len(fits_df) * 100
        
        print("   模型胜率:")
        for model, prop in model_proportions.items():
            print(f"     {model}: {prop:.1f}%")
        
        # Bootstrap胜率
        if not boots_df.empty:
            print("\n9. Bootstrap胜率统计...")
            bootstrap_wins = boots_df.groupby('model')['win_rate'].mean()
            print("   Bootstrap平均胜率:")
            for model, rate in bootstrap_wins.items():
                print(f"     {model}: {rate:.1%}")
        
        print(f"\n✅ 完整分析完成！")
        print(f"结束时间: {datetime.now()}")
        
        return fits_df, boots_df
        
    except Exception as e:
        print(f"❌ 分析失败: {str(e)}")
        import traceback
        traceback.print_exc()
        return None, None

def analyze_results(fits_df, boots_df):
    """分析结果"""
    
    print("\n" + "=" * 80)
    print("结果分析")
    print("=" * 80)
    
    if fits_df is None or fits_df.empty:
        print("❌ 没有拟合结果可分析")
        return
    
    # 1. 整体模型比较
    print("\n1. 整体模型比较:")
    model_stats = fits_df.groupby('model').agg({
        'AIC': ['count', 'mean', 'std'],
        'BIC': ['mean', 'std'],
        'delta_AIC': ['mean', 'std']
    }).round(2)
    
    print(model_stats)
    
    # 2. 按任务分析
    print("\n2. 按任务分析:")
    for task in fits_df['task'].unique():
        task_data = fits_df[fits_df['task'] == task]
        print(f"\n   {task}任务:")
        
        # 最佳模型统计
        best_models = task_data.groupby('vlm')['model'].first()
        model_counts = best_models.value_counts()
        
        print(f"     最佳模型分布:")
        for model, count in model_counts.items():
            print(f"       {model}: {count} 个模型")
        
        # 平均AIC
        avg_aic = task_data.groupby('model')['AIC'].mean().sort_values()
        print(f"     平均AIC排序:")
        for model, aic in avg_aic.items():
            print(f"       {model}: {aic:.2f}")
    
    # 3. 按模型分析
    print("\n3. 按VLM模型分析:")
    for vlm in fits_df['vlm'].unique():
        vlm_data = fits_df[fits_df['vlm'] == vlm]
        print(f"\n   {vlm}:")
        
        # 最佳模型统计
        best_models = vlm_data.groupby('task')['model'].first()
        model_counts = best_models.value_counts()
        
        print(f"     最佳模型分布:")
        for model, count in model_counts.items():
            print(f"       {model}: {count} 个任务")
        
        # 平均AIC
        avg_aic = vlm_data.groupby('model')['AIC'].mean().sort_values()
        print(f"     平均AIC排序:")
        for model, aic in avg_aic.items():
            print(f"       {model}: {aic:.2f}")
    
    # 4. Bootstrap分析
    if not boots_df.empty:
        print("\n4. Bootstrap分析:")
        bootstrap_summary = boots_df.groupby('model')['win_rate'].agg(['count', 'mean', 'std']).round(3)
        print(bootstrap_summary)

def main():
    """主函数"""
    
    # 运行Self-report分析
    fits_df, boots_df = run_selfreport_analysis()
    
    if fits_df is not None:
        # 分析结果
        analyze_results(fits_df, boots_df)
        
        print("\n" + "=" * 80)
        print("分析完成！")
        print("=" * 80)
        print("文件输出:")
        print("  - ../../data/model_fitting/vlm_selfreport_fits.csv: 拟合结果")
        print("  - ../../data/model_fitting/vlm_selfreport_bootstrap.csv: Bootstrap结果")
        print("\n修正要点:")
        print("  ✅ 使用qid进行正确的分组")
        print("  ✅ 确保比较的是相同问题")
        print("  ✅ Bootstrap时保持问题结构")
        print("  ✅ 按(task, model)分组，但内部使用qid")
    else:
        print("❌ 分析失败")

if __name__ == "__main__":
    main()
