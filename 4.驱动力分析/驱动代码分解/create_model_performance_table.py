#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
模型性能对比表生成脚本

功能：
1. 从模型性能摘要文件中提取关键指标
2. 生成简洁的模型性能对比表
3. 突出最佳模型
4. 保存为LaTeX表格格式

作者：AI助手
日期：2025年1月
"""

import pandas as pd
import numpy as np
from pathlib import Path
import re

def load_performance_data():
    """加载模型性能数据"""
    try:
        # 从CSV文件中读取模型性能数据
        # 使用绝对路径确保能找到文件
        csv_file = Path(r'f:\BaiduSyncdisk\论文\非洲城市发展和驱动力分析\代码\基于GISA不透水面分析_2025.07.16\4.驱动力分析\分析结果\model_performance_summary.csv')
        
        if not csv_file.exists():
            print(f"未找到性能摘要文件: {csv_file}")
            return None
            
        print(f"加载性能摘要文件: {csv_file}")
        
        # 读取CSV文件
        df = pd.read_csv(csv_file, encoding='utf-8')
        
        # 定义模型名称映射
        model_mapping = {
            'expansion': '扩张量',
            'log_expansion': '对数扩张量', 
            'expansion_normalized': '标准化扩张量',
            'expansion_95': '95%截断扩张量',
            'cumulative_expansion': '累积扩张量'
        }
        
        # 转换数据格式
        performance_data = []
        
        for _, row in df.iterrows():
            target_var = row['target_variable']
            if target_var in model_mapping:
                display_name = model_mapping[target_var]
                r2 = row['test_r2']
                rmse = row['test_rmse']
                
                performance_data.append({
                    'model_name': display_name,
                    'model_key': target_var,
                    'r2': r2,
                    'rmse': rmse
                })
                print(f"提取 {display_name}: R²={r2:.4f}, RMSE={rmse:.4f}")
        
        if not performance_data:
            print("未能从CSV文件中提取到性能数据")
            return None
            
        result_df = pd.DataFrame(performance_data)
        print(f"\n成功提取 {len(result_df)} 个模型的性能数据")
        return result_df
        
    except Exception as e:
        print(f"加载性能数据时出错: {e}")
        return None

def create_performance_table(df):
    """创建性能对比表"""
    try:
        # 按R²降序排列
        df_sorted = df.sort_values('r2', ascending=False).copy()
        
        # 标记最佳模型
        df_sorted['is_best'] = df_sorted['r2'] == df_sorted['r2'].max()
        
        print("\n模型性能对比表:")
        print("=" * 50)
        print(f"{'模型':<15} {'R²':<10} {'RMSE':<10} {'最佳':<5}")
        print("-" * 50)
        
        for _, row in df_sorted.iterrows():
            best_mark = "★" if row['is_best'] else ""
            print(f"{row['model_name']:<15} {row['r2']:<10.4f} {row['rmse']:<10.4f} {best_mark:<5}")
        
        return df_sorted
        
    except Exception as e:
        print(f"创建性能表时出错: {e}")
        return None

def generate_latex_table(df):
    """生成LaTeX表格代码"""
    try:
        latex_code = []
        latex_code.append("\\begin{table}[htbp]")
        latex_code.append("\\centering")
        latex_code.append("\\caption{模型性能对比}")
        latex_code.append("\\label{tab:model_performance}")
        latex_code.append("\\begin{tabular}{lcc}")
        latex_code.append("\\toprule")
        latex_code.append("模型 & R² & RMSE \\\\")
        latex_code.append("\\midrule")
        
        for _, row in df.iterrows():
            model_name = row['model_name']
            r2_str = f"{row['r2']:.4f}"
            rmse_str = f"{row['rmse']:.4f}"
            
            # 突出显示最佳模型
            if row['is_best']:
                model_name = f"\\textbf{{{model_name}}}"
                r2_str = f"\\textbf{{{r2_str}}}"
                rmse_str = f"\\textbf{{{rmse_str}}}"
            
            latex_code.append(f"{model_name} & {r2_str} & {rmse_str} \\\\")
        
        latex_code.append("\\bottomrule")
        latex_code.append("\\end{tabular}")
        latex_code.append("\\end{table}")
        
        return "\n".join(latex_code)
        
    except Exception as e:
        print(f"生成LaTeX表格时出错: {e}")
        return None

def save_table(df, latex_code):
    """保存表格文件"""
    try:
        # 创建输出目录
        output_dir = Path('outputs/tables')
        output_dir.mkdir(parents=True, exist_ok=True)
        
        # 保存CSV格式
        csv_file = output_dir / 'model_performance_comparison.csv'
        df[['model_name', 'r2', 'rmse']].to_csv(csv_file, index=False, encoding='utf-8')
        print(f"\nCSV表格已保存: {csv_file}")
        
        # 保存LaTeX格式
        tex_file = output_dir / 'model_performance_table.tex'
        with open(tex_file, 'w', encoding='utf-8') as f:
            f.write(latex_code)
        print(f"LaTeX表格已保存: {tex_file}")
        
        return True
        
    except Exception as e:
        print(f"保存表格时出错: {e}")
        return False

def print_summary(df):
    """打印性能摘要"""
    try:
        best_model = df.loc[df['is_best'].idxmax()]
        
        print("\n" + "=" * 60)
        print("模型性能对比摘要")
        print("=" * 60)
        print(f"最佳模型: {best_model['model_name']}")
        print(f"最高R²: {best_model['r2']:.4f}")
        print(f"对应RMSE: {best_model['rmse']:.4f}")
        print("\n各模型排名:")
        
        for i, (_, row) in enumerate(df.iterrows(), 1):
            print(f"{i}. {row['model_name']}: R²={row['r2']:.4f}, RMSE={row['rmse']:.4f}")
        
    except Exception as e:
        print(f"打印摘要时出错: {e}")

def main():
    """主函数"""
    print("开始生成模型性能对比表...")
    
    # 加载性能数据
    df = load_performance_data()
    if df is None:
        print("❌ 模型性能对比表生成失败")
        return
    
    # 创建性能表
    df_table = create_performance_table(df)
    if df_table is None:
        print("❌ 模型性能对比表生成失败")
        return
    
    # 生成LaTeX表格
    latex_code = generate_latex_table(df_table)
    if latex_code is None:
        print("❌ 模型性能对比表生成失败")
        return
    
    # 保存表格
    if not save_table(df_table, latex_code):
        print("❌ 模型性能对比表生成失败")
        return
    
    # 打印摘要
    print_summary(df_table)
    
    print("\n✅ 模型性能对比表生成完成!")
    print("📁 输出文件:")
    print("   - outputs/tables/model_performance_comparison.csv")
    print("   - outputs/tables/model_performance_table.tex")

if __name__ == "__main__":
    main()