"""
运行Logits数据分析 - 包含300次Bootstrap
使用修复后的代码生成更合理的AIC值，并包含300次Bootstrap分析
"""

import pandas as pd
import numpy as np
import sys
import time
import os
from datetime import datetime
import warnings
warnings.filterwarnings('ignore')

# 导入修复后的模块
from vlm_metacog_fit_fixed import (
    prepare_dataframe_corrected, 
    default_inits_and_bounds_fixed,
    default_inits_and_bounds_no_sdt_plus,
    fit_unit_corrected_fixed,
    bootstrap_unit_corrected
)

def run_logits_analysis():
    """运行Logits数据分析 - 不包含SDT+和SDT++，包含300次Bootstrap"""
    print("=" * 80)
    print("VLM元认知模型拟合 - Logits数据分析")
    print("=" * 80)
    print(f"开始时间: {datetime.now()}")
    
    try:
        # 加载数据
        print("\n1. 加载数据...")
        df = pd.read_csv('../../data/logits/vlm_merged_models_logits_only.csv')
        pre = prepare_dataframe_corrected(df)
        model_specs = default_inits_and_bounds_no_sdt_plus()
        
        print(f"   数据形状: {df.shape}")
        print(f"   任务: {sorted(df['task'].unique())}")
        print(f"   VLM模型: {sorted(df['model'].unique())}")
        
        # 显示每个VLM的数据统计
        print("\n2. 数据统计...")
        for vlm in sorted(df['model'].unique()):
            vlm_data = df[df['model'] == vlm]
            print(f"   {vlm}:")
            for task in sorted(vlm_data['task'].unique()):
                task_data = vlm_data[vlm_data['task'] == task]
                print(f"     {task}: {len(task_data)} 个试次, {task_data['qid'].nunique()} 个唯一qid")
        
        print("\n3. 运行完整分析...")
        print("   这可能需要几分钟时间...")
        
        # 初始化结果文件（只在文件不存在时创建头部）
        fits_file = '../../data/model_fitting/vlm_logits_fits.csv'
        bootstrap_file = '../../data/model_fitting/vlm_logits_bootstrap.csv'
        
        # 只在文件不存在时创建CSV头部
        if not os.path.exists(fits_file):
            header = ['task', 'vlm', 'model', 'nll', 'AIC', 'BIC', 'n_params', 'n_trials', 'delta_AIC', 'delta_BIC']
            pd.DataFrame(columns=header).to_csv(fits_file, index=False)
            print(f"创建新的拟合结果文件: {fits_file}")
        else:
            print(f"使用现有拟合结果文件: {fits_file}")
        
        if not os.path.exists(bootstrap_file):
            bootstrap_header = ['task', 'vlm', 'model', 'win_rate']
            pd.DataFrame(columns=bootstrap_header).to_csv(bootstrap_file, index=False)
            print(f"创建新的Bootstrap结果文件: {bootstrap_file}")
        else:
            print(f"使用现有Bootstrap结果文件: {bootstrap_file}")
        print()
        
        # 分组处理
        units = list(pre.groupby(['task', 'model'], sort=False))
        total_units = len(units)
        
        print(f"总共需要分析 {total_units} 个模型-任务组合")
        
        start_time = time.time()
        
        for i, ((task, vlm), sub) in enumerate(units, 1):
            print(f"[{i}/{total_units}] 分析 {vlm} - {task} ({len(sub)} 个试次)")
            
            # 拟合模型
            fit_df = fit_unit_corrected_fixed(sub, model_specs, random_restarts=1)
            
            if len(fit_df) > 0:
                # 添加任务和VLM信息
                fit_df['task'] = task
                fit_df['vlm'] = vlm
                
                # 重新排列列顺序
                fit_df = fit_df[['task', 'vlm', 'model', 'nll', 'AIC', 'BIC', 'n_params', 'n_trials', 'delta_AIC', 'delta_BIC']]
                
                # 保存拟合结果
                fit_df.to_csv(fits_file, mode='a', header=False, index=False)
                
                # 显示拟合结果摘要
                min_aic = fit_df['AIC'].min()
                max_aic = fit_df['AIC'].max()
                gap = max_aic - min_aic
                
                print(f"    拟合AIC范围: {min_aic:.1f} - {max_aic:.1f} (差距: {gap:.1f})")
                
                # 显示最佳模型
                best_model = fit_df.loc[fit_df['AIC'].idxmin(), 'model']
                print(f"    最佳模型: {best_model}")
                
                # 进行Bootstrap分析
                print(f"    进行 300 次Bootstrap...")
                bootstrap_start = time.time()
                
                try:
                    bootstrap_df = bootstrap_unit_corrected(sub, model_specs, n_boot=300, seed=42, show_progress=False)
                    
                    if len(bootstrap_df) > 0:
                        # 添加任务和VLM信息
                        bootstrap_df['task'] = task
                        bootstrap_df['vlm'] = vlm
                        
                        # 重新排列列顺序
                        bootstrap_df = bootstrap_df[['task', 'vlm', 'model', 'win_rate']]
                        
                        # 保存Bootstrap结果
                        bootstrap_df.to_csv(bootstrap_file, mode='a', header=False, index=False)
                        
                        bootstrap_time = time.time() - bootstrap_start
                        print(f"    ✅ Bootstrap完成 ({bootstrap_time:.1f}秒)")
                    else:
                        print(f"    ⚠️ Bootstrap结果为空")
                        
                except Exception as e:
                    print(f"    ❌ Bootstrap失败: {e}")
            
            # 显示进度
            if i % 3 == 0 or i == total_units:
                elapsed = time.time() - start_time
                avg_time = elapsed / i
                remaining = (total_units - i) * avg_time
                print(f"进度: {i}/{total_units} ({i/total_units*100:.1f}%)")
                print(f"已用时间: {elapsed/60:.1f}分钟, 预计剩余: {remaining/60:.1f}分钟")
                print()
        
        total_time = time.time() - start_time
        print(f"\n✅ 分析完成！总时间: {total_time/60:.1f} 分钟")
        
        # 保存结果
        print("\n4. 保存结果...")
        print(f"   ✅ 拟合结果: {fits_file}")
        print(f"   ✅ Bootstrap结果: {bootstrap_file}")
        
        print("\n5. 结果分析...")
        # 读取并显示结果统计
        try:
            final_fits = pd.read_csv(fits_file)
            final_bootstrap = pd.read_csv(bootstrap_file)
            print(f"   拟合结果: {len(final_fits)} 行")
            print(f"   Bootstrap结果: {len(final_bootstrap)} 行")
            
            # 显示最佳模型
            print("\n6. 最佳模型分析...")
            best_models = final_fits.groupby(['task', 'vlm']).first().reset_index()
            for _, row in best_models.iterrows():
                print(f"   {row['vlm']} - {row['task']}: {row['model']} (AIC: {row['AIC']:.1f})")
                
        except Exception as e:
            print(f"   读取结果文件时出错: {e}")
        
        print("\n" + "=" * 80)
        print("✅ Logits分析完成！")
        print("=" * 80)
        
    except Exception as e:
        print(f"\n❌ 分析过程中出现错误: {e}")
        print("请检查数据文件和依赖模块")
        return False
    
    return True

if __name__ == "__main__":
    run_logits_analysis()
