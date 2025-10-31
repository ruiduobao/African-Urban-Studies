#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
生成特征重要性排序图
展示前10个关键驱动因子，按类别分组的横向条形图
"""

import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import numpy as np
from pathlib import Path
import matplotlib.font_manager as fm

# 设置中文字体
plt.rcParams['font.sans-serif'] = ['SimHei', 'DejaVu Sans']
plt.rcParams['axes.unicode_minus'] = False

def load_feature_importance_data():
    """加载特征重要性数据"""
    try:
        # 加载综合特征重要性数据
        importance_file = Path('../分析结果/feature_importance_comprehensive.csv')
        if not importance_file.exists():
            print(f"特征重要性文件不存在: {importance_file}")
            return None
            
        df = pd.read_csv(importance_file)
        print(f"成功加载特征重要性数据，形状: {df.shape}")
        print(f"列名: {df.columns.tolist()}")
        return df
        
    except Exception as e:
        print(f"加载特征重要性数据时出错: {e}")
        return None

def create_feature_importance_plot(df, target_variable='expansion_normalized'):
    """创建特征重要性排序图"""
    try:
        # 选择目标变量的综合重要性评分
        importance_col = f'{target_variable}_composite'
        if importance_col not in df.columns:
            print(f"未找到列: {importance_col}")
            print(f"可用列: {df.columns.tolist()}")
            # 使用平均综合重要性列
            if 'avg_composite_importance' in df.columns:
                importance_col = 'avg_composite_importance'
                print(f"使用列: {importance_col}")
            else:
                print("未找到任何综合重要性列")
                return None
        
        # 按重要性排序并选择前10个
        df_sorted = df.nlargest(10, importance_col)
        
        # 定义类别颜色映射
        category_colors = {
            '人口因子': '#FF6B6B',
            '区位因子': '#4ECDC4', 
            '地形因子': '#45B7D1',
            '夜光因子': '#96CEB4',
            '时间效应': '#FFEAA7',
            '气候因子': '#DDA0DD'
        }
        
        # 创建图形
        fig, ax = plt.subplots(figsize=(12, 8))
        
        # 获取颜色列表
        colors = [category_colors.get(cat, '#95A5A6') for cat in df_sorted['category']]
        
        # 创建横向条形图
        bars = ax.barh(range(len(df_sorted)), df_sorted[importance_col], 
                      color=colors, alpha=0.8, edgecolor='white', linewidth=1)
        
        # 设置y轴标签
        ax.set_yticks(range(len(df_sorted)))
        ax.set_yticklabels(df_sorted['feature'], fontsize=11)
        
        # 设置标题和标签
        ax.set_xlabel('综合重要性评分', fontsize=12, fontweight='bold')
        ax.set_title('前10个关键驱动因子重要性排序\n(基于XGBoost、排列重要性和SHAP的综合评分)', 
                    fontsize=14, fontweight='bold', pad=20)
        
        # 在条形图上添加数值标签
        for i, (bar, value) in enumerate(zip(bars, df_sorted[importance_col])):
            ax.text(value + 0.001, bar.get_y() + bar.get_height()/2, 
                   f'{value:.3f}', ha='left', va='center', fontsize=10)
        
        # 创建图例
        legend_elements = [plt.Rectangle((0,0),1,1, facecolor=color, alpha=0.8, label=category) 
                          for category, color in category_colors.items() 
                          if category in df_sorted['category'].values]
        
        ax.legend(handles=legend_elements, loc='lower right', 
                 frameon=True, fancybox=True, shadow=True)
        
        # 美化图形
        ax.spines['top'].set_visible(False)
        ax.spines['right'].set_visible(False)
        ax.spines['left'].set_linewidth(0.5)
        ax.spines['bottom'].set_linewidth(0.5)
        ax.grid(axis='x', alpha=0.3, linestyle='--')
        
        # 调整布局
        plt.tight_layout()
        
        # 保存图片
        output_dir = Path('outputs/figures')
        output_dir.mkdir(parents=True, exist_ok=True)
        
        # 保存为高质量图片
        output_file = output_dir / 'feature_importance_ranking.png'
        plt.savefig(output_file, dpi=300, bbox_inches='tight', 
                   facecolor='white', edgecolor='none')
        
        # 同时保存为PDF格式（适合论文）
        pdf_file = output_dir / 'feature_importance_ranking.pdf'
        plt.savefig(pdf_file, bbox_inches='tight', 
                   facecolor='white', edgecolor='none')
        
        print(f"特征重要性排序图已保存:")
        print(f"  PNG: {output_file}")
        print(f"  PDF: {pdf_file}")
        
        plt.show()
        return output_file
        
    except Exception as e:
        print(f"创建特征重要性图时出错: {e}")
        import traceback
        traceback.print_exc()
        return None

def print_top_features_summary(df, target_variable='expansion_normalized'):
    """打印前10个特征的摘要信息"""
    try:
        importance_col = f'{target_variable}_composite'
        if importance_col not in df.columns:
            if 'avg_composite_importance' in df.columns:
                importance_col = 'avg_composite_importance'
            else:
                return
        
        df_sorted = df.nlargest(10, importance_col)
        
        print("\n=" * 60)
        print("前10个关键驱动因子摘要")
        print("=" * 60)
        
        for i, (_, row) in enumerate(df_sorted.iterrows(), 1):
            print(f"{i:2d}. {row['feature']:20s} | {row['category']:8s} | {row[importance_col]:.4f}")
        
        # 按类别统计
        print("\n按类别统计:")
        category_stats = df_sorted.groupby('category')[importance_col].agg(['count', 'mean']).round(4)
        for category, stats in category_stats.iterrows():
            print(f"  {category:8s}: {stats['count']}个特征, 平均重要性 {stats['mean']:.4f}")
            
    except Exception as e:
        print(f"打印摘要时出错: {e}")

def main():
    """主函数"""
    print("开始生成特征重要性排序图...")
    
    # 加载数据
    df = load_feature_importance_data()
    if df is None:
        print("无法加载特征重要性数据，退出")
        return
    
    # 打印数据概览
    print(f"\n数据概览:")
    print(f"特征数量: {len(df)}")
    print(f"类别数量: {df['category'].nunique()}")
    print(f"类别分布: {df['category'].value_counts().to_dict()}")
    
    # 创建图形
    output_file = create_feature_importance_plot(df)
    
    if output_file:
        # 打印摘要
        print_top_features_summary(df)
        print(f"\n✅ 特征重要性排序图生成完成!")
        print(f"📁 输出文件: {output_file}")
    else:
        print("❌ 特征重要性排序图生成失败")

if __name__ == "__main__":
    main()