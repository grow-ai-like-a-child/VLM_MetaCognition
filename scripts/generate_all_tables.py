#!/usr/bin/env python3
"""
生成所有表格数据的主脚本
"""

import os
import sys
import subprocess

def run_table_generation(script_path, description):
    """运行表格生成脚本"""
    print(f"\n{'='*60}")
    print(f"运行: {description}")
    print(f"脚本: {script_path}")
    print(f"{'='*60}")
    
    try:
        # 切换到脚本目录
        script_dir = os.path.dirname(script_path)
        script_name = os.path.basename(script_path)
        
        if script_dir:
            os.chdir(script_dir)
        
        # 运行脚本
        result = subprocess.run([sys.executable, script_name], 
                              capture_output=True, text=True, timeout=300)
        
        if result.returncode == 0:
            print("✅ 生成成功")
            if result.stdout:
                print("输出:")
                print(result.stdout)
        else:
            print("❌ 生成失败")
            if result.stderr:
                print("错误:")
                print(result.stderr)
                
    except subprocess.TimeoutExpired:
        print("⏰ 生成超时")
    except Exception as e:
        print(f"❌ 运行错误: {e}")

def main():
    """主函数"""
    print("论文核心表格数据生成")
    print("生成 Table 1, 2, 3 的CSV数据")
    
    # 获取当前目录
    base_dir = os.path.dirname(os.path.abspath(__file__))
    
    # 定义表格生成任务
    table_generations = [
        {
            'script': os.path.join(base_dir, 'generate_table1.py'),
            'description': 'Table 1: 个体VLM的logits与self-report置信度相关性'
        },
        {
            'script': os.path.join(base_dir, 'generate_table2.py'),
            'description': 'Table 2: 模型拟合结果对比'
        },
        {
            'script': os.path.join(base_dir, 'generate_table3.py'),
            'description': 'Table 3: 方法比较汇总统计'
        }
    ]
    
    # 运行所有表格生成
    for gen in table_generations:
        if os.path.exists(gen['script']):
            run_table_generation(gen['script'], gen['description'])
        else:
            print(f"❌ 脚本不存在: {gen['script']}")
    
    print(f"\n{'='*60}")
    print("所有表格生成完成")
    print("检查 results/tables/ 文件夹中的CSV文件")
    print(f"{'='*60}")
    
    # 列出生成的文件
    print("\n生成的文件:")
    results_dir = os.path.join(os.path.dirname(base_dir), 'results', 'tables')
    if os.path.exists(results_dir):
        csv_files = [f for f in os.listdir(results_dir) if f.endswith('.csv')]
        for csv_file in sorted(csv_files):
            print(f"  - {csv_file}")

if __name__ == "__main__":
    main()
