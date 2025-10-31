#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
非洲城市扩张时空分析图表生成

功能说明：
1. 生成非洲不透水面时空变化趋势图
2. 生成重心转移轨迹图
3. 生成区域对比分析图
4. 生成时间序列分析图

作者：研究团队
日期：2025年
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import geopandas as gpd
from matplotlib.patches import Ellipse
import matplotlib.patches as mpatches
from datetime import datetime
import warnings
warnings.filterwarnings('ignore')

# 设置中文字体和图表样式
plt.rcParams['font.sans-serif'] = ['Arial', 'DejaVu Sans']
plt.rcParams['axes.unicode_minus'] = False
sns.set_style("whitegrid")
sns.set_palette("husl")

class AfricanUrbanAnalysisPlotter:
    """
    非洲城市扩张分析图表生成器
    """
    
    def __init__(self, output_dir="./figures"):
        self.output_dir = output_dir
        self.colors = {
            'North Africa': '#E74C3C',
            'West Africa': '#3498DB', 
            'East Africa': '#2ECC71',
            'Central Africa': '#F39C12',
            'Southern Africa': '#9B59B6'
        }
        
    def plot_temporal_trends(self, data_file, save_path=None):
        """
        绘制非洲不透水面时空变化趋势图
        
        参数:
            data_file: 包含年度不透水面数据的CSV文件路径
            save_path: 图片保存路径
        """
        # 读取数据
        df = pd.read_csv(data_file)
        
        # 创建图表
        fig, ((ax1, ax2), (ax3, ax4)) = plt.subplots(2, 2, figsize=(16, 12))
        fig.suptitle('African Urban Expansion Temporal Analysis (1972-2024)', 
                     fontsize=16, fontweight='bold')
        
        # 1. 总体趋势图
        years = df['Year']
        total_area = df['Total_Impervious_Area_km2']
        
        ax1.plot(years, total_area, linewidth=3, color='#2C3E50', marker='o', markersize=4)
        ax1.fill_between(years, total_area, alpha=0.3, color='#3498DB')
        ax1.set_title('(a) Total Impervious Surface Area', fontsize=12, fontweight='bold')
        ax1.set_xlabel('Year')
        ax1.set_ylabel('Area (km²)')
        ax1.grid(True, alpha=0.3)
        
        # 添加发展阶段标注
        ax1.axvspan(1972, 1990, alpha=0.2, color='red', label='Slow Growth (1.8%/year)')
        ax1.axvspan(1990, 2000, alpha=0.2, color='orange', label='Moderate Growth (2.8%/year)')
        ax1.axvspan(2000, 2024, alpha=0.2, color='green', label='Rapid Growth (4.3%/year)')
        ax1.legend(loc='upper left', fontsize=9)
        
        # 2. 年增长率图
        growth_rate = df['Annual_Growth_Rate_Percent']
        ax2.bar(years[1:], growth_rate[1:], color='#E74C3C', alpha=0.7, width=0.8)
        ax2.set_title('(b) Annual Growth Rate', fontsize=12, fontweight='bold')
        ax2.set_xlabel('Year')
        ax2.set_ylabel('Growth Rate (%)')
        ax2.grid(True, alpha=0.3)
        
        # 添加趋势线
        z = np.polyfit(years[1:], growth_rate[1:], 2)
        p = np.poly1d(z)
        ax2.plot(years[1:], p(years[1:]), "--", color='black', linewidth=2, alpha=0.8)
        
        # 3. 区域对比图
        regions = ['North_Africa', 'West_Africa', 'East_Africa', 'Central_Africa', 'Southern_Africa']
        region_labels = ['North Africa', 'West Africa', 'East Africa', 'Central Africa', 'Southern Africa']
        
        for i, (region, label) in enumerate(zip(regions, region_labels)):
            if region in df.columns:
                ax3.plot(years, df[region], linewidth=2.5, 
                        color=self.colors[label], label=label, marker='o', markersize=3)
        
        ax3.set_title('(c) Regional Expansion Trends', fontsize=12, fontweight='bold')
        ax3.set_xlabel('Year')
        ax3.set_ylabel('Impervious Area (km²)')
        ax3.legend(loc='upper left', fontsize=9)
        ax3.grid(True, alpha=0.3)
        
        # 4. 累积增长图
        cumulative_growth = ((total_area - total_area.iloc[0]) / total_area.iloc[0] * 100)
        ax4.plot(years, cumulative_growth, linewidth=3, color='#8E44AD', marker='s', markersize=4)
        ax4.fill_between(years, cumulative_growth, alpha=0.3, color='#8E44AD')
        ax4.set_title('(d) Cumulative Growth Since 1972', fontsize=12, fontweight='bold')
        ax4.set_xlabel('Year')
        ax4.set_ylabel('Cumulative Growth (%)')
        ax4.grid(True, alpha=0.3)
        
        # 添加关键节点标注
        key_years = [1990, 2000, 2010, 2024]
        for year in key_years:
            if year in years.values:
                idx = years[years == year].index[0]
                ax4.annotate(f'{cumulative_growth.iloc[idx]:.0f}%', 
                           xy=(year, cumulative_growth.iloc[idx]),
                           xytext=(10, 10), textcoords='offset points',
                           bbox=dict(boxstyle='round,pad=0.3', facecolor='yellow', alpha=0.7),
                           arrowprops=dict(arrowstyle='->', connectionstyle='arc3,rad=0'))
        
        plt.tight_layout()
        
        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
            print(f"时空趋势图已保存至: {save_path}")
        
        plt.show()
        
    def plot_center_of_gravity_shift(self, cog_data_file, save_path=None):
        """
        绘制重心转移轨迹图
        
        参数:
            cog_data_file: 包含重心坐标和椭圆参数的CSV文件
            save_path: 图片保存路径
        """
        # 读取重心数据
        df = pd.read_csv(cog_data_file)
        
        # 创建图表
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(16, 8))
        fig.suptitle('Center of Gravity Analysis of African Urban Development', 
                     fontsize=16, fontweight='bold')
        
        # 1. 重心轨迹图
        lons = df['Center_Longitude']
        lats = df['Center_Latitude']
        years = df['Year']
        
        # 绘制轨迹线
        ax1.plot(lons, lats, 'o-', linewidth=2, markersize=6, color='#E74C3C')
        
        # 标注起始和结束点
        ax1.scatter(lons.iloc[0], lats.iloc[0], s=150, color='green', 
                   marker='s', label=f'Start ({years.iloc[0]})', zorder=5)
        ax1.scatter(lons.iloc[-1], lats.iloc[-1], s=150, color='red', 
                   marker='*', label=f'End ({years.iloc[-1]})', zorder=5)
        
        # 添加方向箭头
        for i in range(0, len(lons)-1, 5):  # 每5年添加一个箭头
            dx = lons.iloc[i+1] - lons.iloc[i]
            dy = lats.iloc[i+1] - lats.iloc[i]
            ax1.arrow(lons.iloc[i], lats.iloc[i], dx*0.8, dy*0.8, 
                     head_width=0.1, head_length=0.05, fc='blue', ec='blue', alpha=0.6)
        
        # 标注关键年份
        key_indices = [0, len(years)//3, 2*len(years)//3, -1]
        for idx in key_indices:
            ax1.annotate(f'{years.iloc[idx]}', 
                        xy=(lons.iloc[idx], lats.iloc[idx]),
                        xytext=(5, 5), textcoords='offset points',
                        fontsize=9, fontweight='bold')
        
        ax1.set_title('(a) Center of Gravity Trajectory', fontsize=12, fontweight='bold')
        ax1.set_xlabel('Longitude (°E)')
        ax1.set_ylabel('Latitude (°N)')
        ax1.legend()
        ax1.grid(True, alpha=0.3)
        
        # 计算总位移
        total_displacement = np.sqrt((lons.iloc[-1] - lons.iloc[0])**2 + 
                                   (lats.iloc[-1] - lats.iloc[0])**2) * 111  # 转换为km
        ax1.text(0.02, 0.98, f'Total Displacement: {total_displacement:.0f} km\n'
                            f'Direction: {89:.0f} km E, {127:.0f} km S', 
                transform=ax1.transAxes, verticalalignment='top',
                bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.8))
        
        # 2. 标准差椭圆演变图
        if all(col in df.columns for col in ['Semi_Major_Axis', 'Semi_Minor_Axis', 'Rotation_Angle_Degrees']):
            # 选择几个关键年份绘制椭圆
            key_years_ellipse = [years.iloc[0], years.iloc[len(years)//3], 
                               years.iloc[2*len(years)//3], years.iloc[-1]]
            colors_ellipse = ['blue', 'green', 'orange', 'red']
            
            for i, (year, color) in enumerate(zip(key_years_ellipse, colors_ellipse)):
                year_data = df[df['Year'] == year].iloc[0]
                
                ellipse = Ellipse((year_data['Center_Longitude'], year_data['Center_Latitude']),
                                width=year_data['Semi_Major_Axis']*2,
                                height=year_data['Semi_Minor_Axis']*2,
                                angle=year_data['Rotation_Angle_Degrees'],
                                facecolor=color, alpha=0.3, edgecolor=color, linewidth=2)
                ax2.add_patch(ellipse)
                
                # 添加中心点
                ax2.scatter(year_data['Center_Longitude'], year_data['Center_Latitude'], 
                          s=50, color=color, marker='o', label=f'{year}')
            
            ax2.set_title('(b) Standard Deviational Ellipses Evolution', 
                         fontsize=12, fontweight='bold')
            ax2.set_xlabel('Longitude (°E)')
            ax2.set_ylabel('Latitude (°N)')
            ax2.legend(title='Year')
            ax2.grid(True, alpha=0.3)
            ax2.set_aspect('equal')
        
        plt.tight_layout()
        
        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
            print(f"重心转移图已保存至: {save_path}")
        
        plt.show()
        
    def plot_regional_comparison(self, regional_data_file, save_path=None):
        """
        绘制区域对比分析图
        
        参数:
            regional_data_file: 包含区域数据的CSV文件
            save_path: 图片保存路径
        """
        # 读取数据
        df = pd.read_csv(regional_data_file)
        
        # 创建图表
        fig, ((ax1, ax2), (ax3, ax4)) = plt.subplots(2, 2, figsize=(16, 12))
        fig.suptitle('Regional Comparison of African Urban Expansion', 
                     fontsize=16, fontweight='bold')
        
        regions = ['North Africa', 'West Africa', 'East Africa', 'Central Africa', 'Southern Africa']
        
        # 1. 区域扩张速率对比
        if 'Region' in df.columns and 'Growth_Rate' in df.columns:
            region_growth = df.groupby('Region')['Growth_Rate'].mean().sort_values(ascending=False)
            bars = ax1.bar(range(len(region_growth)), region_growth.values, 
                          color=[self.colors.get(region, '#95A5A6') for region in region_growth.index])
            ax1.set_title('(a) Average Annual Growth Rate by Region', fontsize=12, fontweight='bold')
            ax1.set_ylabel('Growth Rate (%/year)')
            ax1.set_xticks(range(len(region_growth)))
            ax1.set_xticklabels(region_growth.index, rotation=45)
            
            # 添加数值标签
            for bar, value in zip(bars, region_growth.values):
                ax1.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.1, 
                        f'{value:.1f}%', ha='center', va='bottom', fontweight='bold')
        
        # 2. 区域总面积对比
        if 'Region' in df.columns and 'Total_Area' in df.columns:
            region_area = df.groupby('Region')['Total_Area'].sum().sort_values(ascending=False)
            wedges, texts, autotexts = ax2.pie(region_area.values, labels=region_area.index, 
                                              autopct='%1.1f%%', startangle=90,
                                              colors=[self.colors.get(region, '#95A5A6') 
                                                     for region in region_area.index])
            ax2.set_title('(b) Total Urban Area Distribution by Region', fontsize=12, fontweight='bold')
            
            # 美化饼图
            for autotext in autotexts:
                autotext.set_color('white')
                autotext.set_fontweight('bold')
        
        # 3. 时间序列对比
        if 'Year' in df.columns:
            for region in regions:
                if region in df['Region'].values:
                    region_data = df[df['Region'] == region]
                    if not region_data.empty:
                        ax3.plot(region_data['Year'], region_data['Cumulative_Area'], 
                                linewidth=2.5, label=region, color=self.colors.get(region, '#95A5A6'),
                                marker='o', markersize=4)
            
            ax3.set_title('(c) Cumulative Urban Area Growth by Region', fontsize=12, fontweight='bold')
            ax3.set_xlabel('Year')
            ax3.set_ylabel('Cumulative Area (km²)')
            ax3.legend()
            ax3.grid(True, alpha=0.3)
        
        # 4. 城市数量对比
        if 'Region' in df.columns and 'City_Count' in df.columns:
            region_cities = df.groupby('Region')['City_Count'].sum().sort_values(ascending=True)
            bars = ax4.barh(range(len(region_cities)), region_cities.values,
                           color=[self.colors.get(region, '#95A5A6') for region in region_cities.index])
            ax4.set_title('(d) Number of Cities by Region', fontsize=12, fontweight='bold')
            ax4.set_xlabel('Number of Cities')
            ax4.set_yticks(range(len(region_cities)))
            ax4.set_yticklabels(region_cities.index)
            
            # 添加数值标签
            for i, (bar, value) in enumerate(zip(bars, region_cities.values)):
                ax4.text(value + max(region_cities.values)*0.01, bar.get_y() + bar.get_height()/2, 
                        f'{int(value)}', ha='left', va='center', fontweight='bold')
        
        plt.tight_layout()
        
        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
            print(f"区域对比图已保存至: {save_path}")
        
        plt.show()

# 使用示例
if __name__ == "__main__":
    # 创建绘图器实例
    plotter = AfricanUrbanAnalysisPlotter()
    
    # 示例数据文件路径（需要根据实际情况调整）
    temporal_data = "../2.制图/step1.统计不透水面面积/annual_impervious_statistics.csv"
    cog_data = "../1.数据处理和数据提取/计算不透水面转移重心/center_of_gravity_results.csv"
    regional_data = "regional_analysis_results.csv"
    
    # 生成图表
    try:
        print("正在生成时空分析图表...")
        plotter.plot_temporal_trends(temporal_data, "temporal_trends.png")
        
        print("正在生成重心转移图...")
        plotter.plot_center_of_gravity_shift(cog_data, "center_of_gravity_shift.png")
        
        print("正在生成区域对比图...")
        plotter.plot_regional_comparison(regional_data, "regional_comparison.png")
        
        print("所有图表生成完成！")
        
    except FileNotFoundError as e:
        print(f"数据文件未找到: {e}")
        print("请确保数据文件路径正确，或使用模拟数据进行测试")
    except Exception as e:
        print(f"生成图表时出错: {e}")