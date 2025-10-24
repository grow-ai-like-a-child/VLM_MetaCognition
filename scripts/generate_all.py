#!/usr/bin/env python3
"""
论文完整数据生成主脚本
生成所有表格和图表数据
"""

import os
import sys
import subprocess

def run_script(script_path, description):
    """运行脚本"""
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
        
        return result.returncode == 0
        
    except subprocess.TimeoutExpired:
        print("❌ 脚本超时")
        return False
    except Exception as e:
        print(f"❌ 运行错误: {e}")
        return False

def main():
    """主函数"""
    print("论文完整数据生成")
    print("生成所有表格和图表数据")
    
    # 获取脚本目录
    base_dir = os.path.dirname(os.path.abspath(__file__))
    
    # 定义所有生成任务
    tasks = [
        {
            'script': os.path.join(base_dir, 'generate_all_tables.py'),
            'description': '所有表格数据生成 (Table 1, 2, 3)'
        },
        {
            'script': os.path.join(base_dir, 'generate_figures_self_report.py'),
            'description': 'Self-report图表生成 (Figure 3, S1)'
        },
        {
            'script': os.path.join(base_dir, 'generate_figures_logits.py'),
            'description': 'Logits图表生成 (Figure 3, S1)'
        }
    ]
    
    # 运行所有任务
    success_count = 0
    for task in tasks:
        if os.path.exists(task['script']):
            success = run_script(task['script'], task['description'])
            if success:
                success_count += 1
        else:
            print(f"❌ 脚本不存在: {task['script']}")
    
    print(f"\n{'='*60}")
    print(f"生成完成: {success_count}/{len(tasks)} 个任务成功")
    print("检查 results/ 文件夹中的文件")
    print(f"{'='*60}")
    
    # 列出生成的文件
    print("\n生成的文件:")
    results_dir = os.path.join(os.path.dirname(base_dir), 'results')
    
    # 表格文件
    tables_dir = os.path.join(results_dir, 'tables')
    if os.path.exists(tables_dir):
        print("\n📊 表格文件 (results/tables/):")
        csv_files = [f for f in os.listdir(tables_dir) if f.endswith('.csv')]
        for csv_file in sorted(csv_files):
            print(f"  - {csv_file}")
    
    # 图表文件
    figures_dir = os.path.join(results_dir, 'figures')
    if os.path.exists(figures_dir):
        print("\n📈 图表文件 (results/figures/):")
        for root, dirs, files in os.walk(figures_dir):
            for file in files:
                if file.endswith(('.png', '.pdf', '.svg')):
                    rel_path = os.path.relpath(os.path.join(root, file), figures_dir)
                    print(f"  - {rel_path}")

if __name__ == "__main__":
    main()
