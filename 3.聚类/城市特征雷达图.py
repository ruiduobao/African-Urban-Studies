#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
城市特征雷达图生成器
功能：根据输入的City_ID生成该城市的特征雷达图
作者：锐多宝 (ruiduobao)
日期：2025年1月
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.patches import Polygon
import matplotlib.font_manager as fm
import warnings
warnings.filterwarnings('ignore')

# 设置中文字体
plt.rcParams['font.sans-serif'] = ['SimHei', 'Microsoft YaHei', 'Arial Unicode MS']
plt.rcParams['axes.unicode_minus'] = False

class CityRadarChart:
    """
    城市特征雷达图类
    用于生成单个城市的多维特征雷达图
    """
    
    def __init__(self, data_file):
        """
        初始化雷达图生成器
        
        参数:
        data_file: str, 数据文件路径
        """
        self.data_file = data_file
        self.df = None
        self.feature_groups = {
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
        
    def load_data(self):
        """
        加载数据文件
        """
        try:
            print(f"正在加载数据文件: {self.data_file}")
            self.df = pd.read_csv(self.data_file, encoding='utf-8')
            print(f"数据加载成功，共{len(self.df)}个城市")
            return True
        except Exception as e:
            print(f"数据加载失败: {e}")
            return False
    
    def get_city_data(self, city_id):
        """
        获取指定城市的数据
        
        参数:
        city_id: str, 城市ID
        
        返回:
        dict, 城市数据字典
        """
        if self.df is None:
            print("请先加载数据")
            return None
            
        # 查找城市数据
        city_data = self.df[self.df['City_ID'] == city_id]
        
        if city_data.empty:
            print(f"未找到城市ID: {city_id}")
            return None
            
        return city_data.iloc[0].to_dict()
    
    def normalize_features(self, features_dict):
        """
        标准化特征值到0-1范围
        
        参数:
        features_dict: dict, 特征字典
        
        返回:
        dict, 标准化后的特征字典
        """
        normalized = {}
        
        for group_name, features in features_dict.items():
            normalized[group_name] = {}
            
            for feature_key, feature_name in features.items():
                # 获取该特征在所有城市中的最大值和最小值
                if feature_key in self.df.columns:
                    feature_values = self.df[feature_key].dropna()
                    if len(feature_values) > 0:
                        min_val = feature_values.min()
                        max_val = feature_values.max()
                        
                        # 避免除零错误
                        if max_val != min_val:
                            normalized_val = (features_dict[group_name][feature_key] - min_val) / (max_val - min_val)
                        else:
                            normalized_val = 0.5
                        
                        # 确保值在0-1范围内
                        normalized_val = max(0, min(1, normalized_val))
                        normalized[group_name][feature_name] = normalized_val
                    else:
                        normalized[group_name][feature_name] = 0.5
                else:
                    print(f"警告: 特征 {feature_key} 不存在于数据中")
                    normalized[group_name][feature_name] = 0.5
                    
        return normalized
    
    def create_radar_chart(self, city_id, save_path=None):
        """
        创建城市特征雷达图
        
        参数:
        city_id: str, 城市ID
        save_path: str, 保存路径（可选）
        """
        # 获取城市数据
        city_data = self.get_city_data(city_id)
        if city_data is None:
            return
            
        # 提取特征值
        city_features = {}
        for group_name, features in self.feature_groups.items():
            city_features[group_name] = {}
            for feature_key, feature_name in features.items():
                if feature_key in city_data:
                    city_features[group_name][feature_key] = city_data[feature_key]
                else:
                    city_features[group_name][feature_key] = 0
        
        # 标准化特征值
        normalized_features = self.normalize_features(city_features)
        
        # 创建雷达图
        fig, axes = plt.subplots(2, 2, figsize=(16, 12), subplot_kw=dict(projection='polar'))
        fig.suptitle(f'城市特征雷达图 - {city_id}\n国家: {city_data.get("COUNTRY", "未知")} | 聚类: {city_data.get("cluster", "未知")}', 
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
            ax.set_xticklabels(labels, fontsize=10)
            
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
        
        # 保存图片
        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
            print(f"雷达图已保存到: {save_path}")
        
        plt.show()
        
        # 打印城市基本信息
        self.print_city_info(city_data)
    
    def print_city_info(self, city_data):
        """
        打印城市基本信息
        
        参数:
        city_data: dict, 城市数据
        """
        print("\n" + "="*50)
        print(f"城市基本信息 - {city_data['City_ID']}")
        print("="*50)
        print(f"国家: {city_data.get('COUNTRY', '未知')}")
        print(f"区域: {city_data.get('Region', '未知')}")
        print(f"聚类: {city_data.get('cluster', '未知')}")
        print(f"城市模式: {city_data.get('urban_pattern', '未知')}")
        print(f"不透水面面积: {city_data.get('impervious_area_km2', 0):.2f} km²")
        print(f"总增长量: {city_data.get('Total_Growth', 0):.0f} 像素")
        print(f"LEI主导类型: {city_data.get('lei_dominant_type', '未知')}")
        print("="*50)
    
    def list_available_cities(self, limit=20):
        """
        列出可用的城市ID
        
        参数:
        limit: int, 显示数量限制
        """
        if self.df is None:
            print("请先加载数据")
            return
            
        print(f"\n可用城市列表（前{limit}个）:")
        print("-" * 80)
        print(f"{'City_ID':<15} {'Country':<20} {'Region':<10} {'Cluster':<8} {'Area(km²)':<12}")
        print("-" * 80)
        
        for idx, row in self.df.head(limit).iterrows():
            print(f"{row['City_ID']:<15} {row.get('COUNTRY', 'Unknown'):<20} {row.get('Region', 'Unknown'):<10} "
                  f"{row.get('cluster', 'Unknown'):<8} {row.get('impervious_area_km2', 0):<12.2f}")
        
        if len(self.df) > limit:
            print(f"\n... 还有 {len(self.df) - limit} 个城市")

def main():
    """
    主函数 - 交互式城市雷达图生成
    """
    print("城市特征雷达图生成器")
    print("作者：锐多宝 (ruiduobao)")
    print("=" * 50)
    
    # 初始化雷达图生成器
    data_file = "改进聚类结果.csv"
    radar_chart = CityRadarChart(data_file)
    
    # 加载数据
    if not radar_chart.load_data():
        return
    
    while True:
        print("\n选择操作:")
        print("1. 生成城市雷达图")
        print("2. 查看可用城市列表")
        print("3. 退出")
        
        choice = input("\n请输入选择 (1-3): ").strip()
        
        if choice == '1':
            city_id = input("\n请输入城市ID: ").strip()
            if city_id:
                # 生成保存路径
                save_path = f"charts/城市雷达图_{city_id}.png"
                
                # 创建charts目录（如果不存在）
                import os
                os.makedirs("charts", exist_ok=True)
                
                # 生成雷达图
                radar_chart.create_radar_chart(city_id, save_path)
            else:
                print("请输入有效的城市ID")
                
        elif choice == '2':
            limit = input("\n显示多少个城市？(默认20): ").strip()
            try:
                limit = int(limit) if limit else 20
            except ValueError:
                limit = 20
            radar_chart.list_available_cities(limit)
            
        elif choice == '3':
            print("\n感谢使用！")
            break
            
        else:
            print("\n无效选择，请重新输入")

if __name__ == "__main__":
    main()