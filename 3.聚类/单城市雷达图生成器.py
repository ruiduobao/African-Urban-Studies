#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
单城市雷达图生成器
功能：直接指定City_ID生成该城市的特征雷达图
作者：锐多宝 (ruiduobao)
日期：2025年1月
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.font_manager as fm
import os
import warnings
warnings.filterwarnings('ignore')

# 设置中文字体
plt.rcParams['font.sans-serif'] = ['SimHei', 'Microsoft YaHei', 'Arial Unicode MS']
plt.rcParams['axes.unicode_minus'] = False

def generate_city_radar_chart(city_id, data_file="改进聚类结果.csv", save_chart=True):
    """
    生成指定城市的特征雷达图
    
    参数:
    city_id: str, 城市ID
    data_file: str, 数据文件路径
    save_chart: bool, 是否保存图表
    
    返回:
    bool, 是否成功生成
    """
    
    print(f"正在为城市 {city_id} 生成特征雷达图...")
    
    # 1. 加载数据
    try:
        print(f"加载数据文件: {data_file}")
        df = pd.read_csv(data_file, encoding='utf-8')
        print(f"数据加载成功，共{len(df)}个城市")
    except Exception as e:
        print(f"数据加载失败: {e}")
        return False
    
    # 2. 查找城市数据
    city_data = df[df['City_ID'] == city_id]
    if city_data.empty:
        print(f"未找到城市ID: {city_id}")
        print("\n可用城市示例（前10个）:")
        for i, cid in enumerate(df['City_ID'].head(10)):
            print(f"{i+1}. {cid}")
        return False
    
    city_info = city_data.iloc[0]
    print(f"找到城市: {city_info.get('COUNTRY', '未知')} - {city_id}")
    
    # 3. 定义特征组
    feature_groups = {
        '空间形态特征': {
            'division_index': '空间分离度',
            'num_patches': '斑块数量', 
            'largest_patch_ratio': '最大斑块比例',
            'patch_density_per_km2': '斑块密度'
        },
        '时间发展特征': {
            'Gini_Coefficient': '时间集中度',
            'Avg_Expansion_Intensity': '平均扩张强度',
            'Max_Expansion_Intensity': '最大扩张强度',
            'Std_Expansion_Intensity': '扩张强度变异'
        },
        '规模特征': {
            'Total_Growth': '总增长量',
            'Growth_Rate': '增长率',
            'impervious_area_km2': '不透水面面积',
            'Total_Expansion': '总扩张量'
        },
        'LEI扩张特征': {
            'lei_diversity': 'LEI多样性',
            'lei_stability': 'LEI稳定性', 
            'lei_edge_expansion_dominant_ratio': '边缘扩张比例',
            'lei_infilling_dominant_ratio': '填充扩张比例'
        }
    }
    
    # 4. 标准化特征值
    normalized_features = {}
    
    for group_name, features in feature_groups.items():
        normalized_features[group_name] = {}
        
        for feature_key, feature_name in features.items():
            if feature_key in df.columns:
                # 获取该特征在所有城市中的统计信息
                feature_values = df[feature_key].dropna()
                if len(feature_values) > 0:
                    min_val = feature_values.min()
                    max_val = feature_values.max()
                    current_val = city_info[feature_key]
                    
                    # 标准化到0-1范围
                    if max_val != min_val:
                        normalized_val = (current_val - min_val) / (max_val - min_val)
                    else:
                        normalized_val = 0.5
                    
                    # 确保值在0-1范围内
                    normalized_val = max(0, min(1, normalized_val))
                    normalized_features[group_name][feature_name] = normalized_val
                else:
                    normalized_features[group_name][feature_name] = 0.5
            else:
                print(f"警告: 特征 {feature_key} 不存在于数据中")
                normalized_features[group_name][feature_name] = 0.5
    
    # 5. 创建雷达图
    fig, axes = plt.subplots(2, 2, figsize=(16, 12), subplot_kw=dict(projection='polar'))
    fig.suptitle(f'城市特征雷达图 - {city_id}\n国家: {city_info.get("COUNTRY", "未知")} | 区域: {city_info.get("Region", "未知")} | 聚类: {city_info.get("cluster", "未知")}', 
                fontsize=16, fontweight='bold')
    
    axes = axes.flatten()
    colors = ['#FF6B6B', '#4ECDC4', '#45B7D1', '#96CEB4']
    
    for idx, (group_name, features) in enumerate(normalized_features.items()):
        ax = axes[idx]
        
        # 准备数据
        labels = list(features.keys())
        values = list(features.values())
        
        # 闭合雷达图
        values += values[:1]
        
        # 计算角度
        angles = np.linspace(0, 2 * np.pi, len(labels), endpoint=False).tolist()
        angles += angles[:1]
        
        # 绘制雷达图
        ax.plot(angles, values, 'o-', linewidth=2, label=group_name, color=colors[idx])
        ax.fill(angles, values, alpha=0.25, color=colors[idx])
        
        # 设置标签
        ax.set_xticks(angles[:-1])
        ax.set_xticklabels(labels, fontsize=9)
        
        # 设置径向范围
        ax.set_ylim(0, 1)
        ax.set_yticks([0.2, 0.4, 0.6, 0.8, 1.0])
        ax.set_yticklabels(['0.2', '0.4', '0.6', '0.8', '1.0'], fontsize=8)
        
        # 添加网格
        ax.grid(True, alpha=0.3)
        
        # 设置标题
        ax.set_title(group_name, fontsize=12, fontweight='bold', pad=20)
        
        # 在每个点上显示数值
        for angle, value, label in zip(angles[:-1], values[:-1], labels):
            ax.text(angle, value + 0.05, f'{value:.2f}', 
                   horizontalalignment='center', fontsize=8, color=colors[idx])
    
    plt.tight_layout()
    
    # 6. 保存图片
    if save_chart:
        os.makedirs("charts", exist_ok=True)
        save_path = f"charts/城市雷达图_{city_id}.png"
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        print(f"雷达图已保存到: {save_path}")
    
    plt.show()
    
    # 7. 打印城市详细信息
    print("\n" + "="*60)
    print(f"城市详细信息 - {city_id}")
    print("="*60)
    print(f"国家: {city_info.get('COUNTRY', '未知')}")
    print(f"区域: {city_info.get('Region', '未知')}")
    print(f"聚类: {city_info.get('cluster', '未知')}")
    print(f"城市模式: {city_info.get('urban_pattern', '未知')}")
    print(f"不透水面面积: {city_info.get('impervious_area_km2', 0):.2f} km²")
    print(f"总增长量: {city_info.get('Total_Growth', 0):.0f} 像素")
    print(f"增长率: {city_info.get('Growth_Rate', 0):.4f}")
    print(f"LEI主导类型: {city_info.get('lei_dominant_type', '未知')}")
    print(f"LEI多样性: {city_info.get('lei_diversity', 0):.3f}")
    print(f"时间集中度(基尼系数): {city_info.get('Gini_Coefficient', 0):.3f}")
    print(f"空间分离度: {city_info.get('division_index', 0):.3f}")
    print("="*60)
    
    return True

def list_sample_cities(data_file="改进聚类结果.csv", num_samples=20):
    """
    列出示例城市
    
    参数:
    data_file: str, 数据文件路径
    num_samples: int, 显示数量
    """
    try:
        df = pd.read_csv(data_file, encoding='utf-8')
        print(f"\n可用城市示例（共{len(df)}个城市，显示前{num_samples}个）:")
        print("-" * 80)
        print(f"{'序号':<4} {'City_ID':<15} {'Country':<20} {'Region':<8} {'Cluster':<8} {'Area(km²)':<12}")
        print("-" * 80)
        
        for idx, row in df.head(num_samples).iterrows():
            print(f"{idx+1:<4} {row['City_ID']:<15} {row.get('COUNTRY', 'Unknown'):<20} {row.get('Region', 'Unknown'):<8} "
                  f"{row.get('cluster', 'Unknown'):<8} {row.get('impervious_area_km2', 0):<12.2f}")
        
        if len(df) > num_samples:
            print(f"\n... 还有 {len(df) - num_samples} 个城市")
            
    except Exception as e:
        print(f"读取数据失败: {e}")

if __name__ == "__main__":
    print("单城市雷达图生成器")
    print("作者：锐多宝 (ruiduobao)")
    print("=" * 50)
    
    # 显示示例城市
    list_sample_cities()
    
    # 示例：生成第一个城市的雷达图
    try:
        df = pd.read_csv("改进聚类结果.csv", encoding='utf-8')
        if len(df) > 0:
            sample_city = df.iloc[0]['City_ID']
            print(f"\n正在生成示例城市 {sample_city} 的雷达图...")
            generate_city_radar_chart(sample_city)
        else:
            print("数据文件为空")
    except Exception as e:
        print(f"生成示例失败: {e}")
    
    print("\n使用方法:")
    print("generate_city_radar_chart('你的城市ID')")
    print("例如: generate_city_radar_chart('1')")