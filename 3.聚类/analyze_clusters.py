# -*- coding: utf-8 -*-
"""
目的：分析聚类结果，计算每个聚类的特征统计，理解聚类含义
作者：锐多宝 (ruiduobao)
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from matplotlib import rcParams

# 设置中文字体
rcParams['font.sans-serif'] = ['SimHei', 'Microsoft YaHei']
rcParams['axes.unicode_minus'] = False

# 读取聚类结果
df = pd.read_csv('城市聚类结果.csv')

print(f"数据维度: {df.shape}")
print(f"聚类分布:")
print(df['最优_kmeans_聚类'].value_counts().sort_index())

# 关键特征列表
key_features = [
    'Gini_Coefficient',  # 基尼系数（时间集中度）
    'division_index',    # 空间分离度
    'largest_patch_ratio',  # 最大斑块比例
    'Total_Expansion',   # 总扩张量
    'Avg_Expansion_Intensity',  # 平均扩张强度
    'num_patches',       # 斑块数量
    'lei_dominant_type', # LEI主导扩张类型
    'lei_diversity',     # LEI扩张类型多样性
    'lei_stability',     # LEI扩张模式稳定性
    'impervious_area_km2'  # 不透水面面积
]

# 计算每个聚类的特征统计
print("\n=== 聚类特征分析 ===")
for cluster_id in sorted(df['最优_kmeans_聚类'].unique()):
    cluster_data = df[df['最优_kmeans_聚类'] == cluster_id]
    print(f"\n聚类 {cluster_id} (n={len(cluster_data)}):")
    
    # 数值特征统计
    numeric_features = ['Gini_Coefficient', 'division_index', 'largest_patch_ratio', 
                       'Total_Expansion', 'Avg_Expansion_Intensity', 'num_patches',
                       'lei_diversity', 'lei_stability', 'impervious_area_km2']
    
    for feature in numeric_features:
        if feature in cluster_data.columns:
            values = cluster_data[feature].dropna()
            if len(values) > 0:
                print(f"  {feature}: 均值={values.mean():.3f}, 标准差={values.std():.3f}")
    
    # LEI主导扩张类型分布
    if 'lei_dominant_type' in cluster_data.columns:
        lei_dist = cluster_data['lei_dominant_type'].value_counts()
        print(f"  LEI主导扩张类型分布: {dict(lei_dist)}")
    
    # 基尼系数类别分布
    if 'Gini_Category' in cluster_data.columns:
        gini_dist = cluster_data['Gini_Category'].value_counts()
        print(f"  基尼系数类别分布: {dict(gini_dist)}")
    
    # 城市模式分布
    if 'urban_pattern' in cluster_data.columns:
        pattern_dist = cluster_data['urban_pattern'].value_counts()
        print(f"  城市模式分布: {dict(pattern_dist)}")

# 生成聚类特征对比表
print("\n=== 聚类特征对比表 ===")
comparison_features = ['Gini_Coefficient', 'division_index', 'largest_patch_ratio', 
                      'Total_Expansion', 'Avg_Expansion_Intensity', 'num_patches',
                      'lei_diversity', 'lei_stability', 'impervious_area_km2']

comparison_table = []
for feature in comparison_features:
    if feature in df.columns:
        row = [feature]
        for cluster_id in sorted(df['最优_kmeans_聚类'].unique()):
            cluster_data = df[df['最优_kmeans_聚类'] == cluster_id]
            values = cluster_data[feature].dropna()
            if len(values) > 0:
                row.append(f"{values.mean():.3f}±{values.std():.3f}")
            else:
                row.append("N/A")
        comparison_table.append(row)

# 打印对比表
header = ['特征'] + [f'聚类{i}' for i in sorted(df['最优_kmeans_聚类'].unique())]
print(f"{'特征':<25} {'聚类3':<20} {'聚类1':<20} {'聚类2':<20}")
print("-" * 85)
for row in comparison_table:
    print(f"{row[0]:<25} {row[1]:<20} {row[2]:<20} {row[3]:<20}")

# 保存分析结果
with open('聚类特征分析结果.txt', 'w', encoding='utf-8') as f:
    f.write("非洲城市发展聚类分析结果\n")
    f.write("=" * 50 + "\n\n")
    
    f.write(f"数据维度: {df.shape}\n")
    f.write(f"聚类分布:\n")
    for cluster_id, count in df['最优_kmeans_聚类'].value_counts().sort_index().items():
        f.write(f"  聚类 {cluster_id}: {count} 个城市\n")
    
    f.write("\n聚类特征分析:\n")
    f.write("-" * 30 + "\n")
    
    for cluster_id in sorted(df['最优_kmeans_聚类'].unique()):
        cluster_data = df[df['最优_kmeans_聚类'] == cluster_id]
        f.write(f"\n聚类 {cluster_id} (n={len(cluster_data)}):")
        
        # 特征描述
        gini_mean = cluster_data['Gini_Coefficient'].mean() if 'Gini_Coefficient' in cluster_data.columns else 0
        div_mean = cluster_data['division_index'].mean() if 'division_index' in cluster_data.columns else 0
        expansion_mean = cluster_data['Total_Expansion'].mean() if 'Total_Expansion' in cluster_data.columns else 0
        
        f.write(f"\n  时间集中度(基尼系数): {gini_mean:.3f}")
        f.write(f"\n  空间分离度: {div_mean:.3f}")
        f.write(f"\n  总扩张量: {expansion_mean:.0f}")
        
        # LEI类型分布
        if 'lei_dominant_type' in cluster_data.columns:
            lei_dist = cluster_data['lei_dominant_type'].value_counts()
            f.write(f"\n  主要LEI扩张类型: {lei_dist.index[0] if len(lei_dist) > 0 else 'Unknown'}")
        
        f.write("\n")

print("\n分析完成！结果已保存到 '聚类特征分析结果.txt'")