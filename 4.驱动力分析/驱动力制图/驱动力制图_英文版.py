#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
Driver Factor Analysis Visualization (English Version)
驱动因子分析可视化 - 英文版

This script creates publication-ready visualizations for driver factor analysis
suitable for SCI journal submission.

Author: ruiduobao
Date: 2025
"""

import matplotlib.pyplot as plt
import seaborn as sns
import pandas as pd
import numpy as np
import os
from matplotlib.patches import Rectangle
import warnings
warnings.filterwarnings('ignore')

# Set English fonts and chart style
plt.rcParams['font.sans-serif'] = ['DejaVu Sans', 'Arial', 'Times New Roman']
plt.rcParams['axes.unicode_minus'] = False
sns.set_style("whitegrid")

class DriverAnalysisVisualizerEN:
    """
    Driver Factor Analysis Visualizer - English Version
    驱动因子分析可视化器 - 英文版
    """
    
    def __init__(self, output_dir="output_charts_en"):
        """
        Initialize the visualizer
        初始化可视化器
        
        Args:
            output_dir (str): Output directory for charts
        """
        self.output_dir = output_dir
        
        # Create output directory if it doesn't exist
        # 如果输出目录不存在则创建
        if not os.path.exists(self.output_dir):
            os.makedirs(self.output_dir)
            
        # Individual driver factor importance data (English)
        # 个体驱动因子重要性数据（英文）
        self.individual_data = {
            'Driver Factor': ['Cumulative Expansion', 'Total Population', 'Annual Trend', 
                            'Nighttime Light Intensity', 'Latitude', 'Average Temperature',
                            'Longitude', 'Annual Trend Squared', 'Average Precipitation', 
                            'Terrain Standard Deviation'],
            'Importance': [1.000, 0.184, 0.068, 0.048, 0.048, 0.041, 0.037, 0.036, 0.032, 0.030],
            'Category': ['Temporal Effects', 'Population Factor', 'Temporal Effects', 
                        'Nighttime Light', 'Location Factor', 'Climate Factor',
                        'Location Factor', 'Temporal Effects', 'Climate Factor', 
                        'Terrain Factor']
        }
        
        # Category-wise driver importance data (English)
        # 分类别驱动力重要性数据（英文）
        self.category_data = {
            'Category': ['Temporal Effects', 'Population Factor', 'Location Factor', 
                        'Nighttime Light', 'Climate Factor', 'Terrain Factor'],
            'Comprehensive Importance': [1.104, 0.207, 0.122, 0.065, 0.088, 0.063],
            'Percentage (%)': [73.6, 13.8, 8.1, 4.3, 5.9, 4.2],
            'Variable Count': [3, 2, 4, 2, 3, 4],
            'Average Importance': [0.368, 0.104, 0.031, 0.033, 0.029, 0.016]
        }
        
        # Color scheme for categories
        # 类别颜色方案
        self.category_colors = {
            'Temporal Effects': '#FF6B6B',
            'Population Factor': '#4ECDC4', 
            'Location Factor': '#45B7D1',
            'Nighttime Light': '#96CEB4',
            'Climate Factor': '#FFEAA7',
            'Terrain Factor': '#DDA0DD'
        }
    
    def create_individual_importance_chart(self):
        """
        Create individual driver factor importance ranking chart
        创建个体驱动因子重要性排序图表
        """
        # Create DataFrame
        # 创建数据框
        df = pd.DataFrame(self.individual_data)
        
        # Create figure
        # 创建图形
        plt.figure(figsize=(12, 8))
        
        # Create color list based on categories
        # 根据类别创建颜色列表
        colors = [self.category_colors[cat] for cat in df['Category']]
        
        # Create horizontal bar chart
        # 创建水平条形图
        bars = plt.barh(range(len(df)), df['Importance'], color=colors, alpha=0.8, edgecolor='black', linewidth=0.5)
        
        # Set labels and title
        # 设置标签和标题
        plt.xlabel('Importance Value', fontsize=14, fontweight='bold')
        plt.ylabel('Driver Factors', fontsize=14, fontweight='bold')
        plt.title('Driver Factor Importance Ranking\n(Standardized Expansion Model)', 
                 fontsize=16, fontweight='bold', pad=20)
        
        # Set y-axis labels
        # 设置y轴标签
        plt.yticks(range(len(df)), df['Driver Factor'], fontsize=12)
        
        # Add value labels on bars
        # 在条形上添加数值标签
        for i, (bar, value) in enumerate(zip(bars, df['Importance'])):
            plt.text(value + 0.01, bar.get_y() + bar.get_height()/2, 
                    f'{value:.3f}', va='center', ha='left', fontsize=10, fontweight='bold')
        
        # Create legend
        # 创建图例
        legend_elements = [Rectangle((0,0),1,1, facecolor=color, alpha=0.8, edgecolor='black') 
                          for color in self.category_colors.values()]
        plt.legend(legend_elements, self.category_colors.keys(), 
                  loc='lower right', fontsize=10, title='Categories', title_fontsize=12)
        
        # Adjust layout and save
        # 调整布局并保存
        plt.tight_layout()
        output_path = os.path.join(self.output_dir, 'driver_factor_importance_ranking.png')
        plt.savefig(output_path, dpi=300, bbox_inches='tight', facecolor='white')
        plt.close()
        print(f"Individual driver factor importance chart saved: {output_path}")
    
    def create_category_pie_chart(self):
        """
        Create category-wise driver importance pie chart
        创建分类别驱动力重要性饼图
        """
        # Create DataFrame
        # 创建数据框
        df = pd.DataFrame(self.category_data)
        
        # Create figure
        # 创建图形
        plt.figure(figsize=(10, 8))
        
        # Get colors for pie chart
        # 获取饼图颜色
        colors = [self.category_colors[cat] for cat in df['Category']]
        
        # Create pie chart
        # 创建饼图
        wedges, texts, autotexts = plt.pie(df['Percentage (%)'], 
                                          labels=df['Category'],
                                          colors=colors,
                                          autopct='%1.1f%%',
                                          startangle=90,
                                          explode=[0.05 if x == max(df['Percentage (%)']) else 0 for x in df['Percentage (%)']])
        
        # Enhance text appearance
        # 增强文本外观
        for autotext in autotexts:
            autotext.set_color('white')
            autotext.set_fontweight('bold')
            autotext.set_fontsize(10)
        
        for text in texts:
            text.set_fontsize(11)
            text.set_fontweight('bold')
        
        # Set title
        # 设置标题
        plt.title('Category-wise Driver Importance Distribution\n(Based on Standardized Expansion Model)', 
                 fontsize=14, fontweight='bold', pad=20)
        
        # Ensure circular pie chart
        # 确保饼图为圆形
        plt.axis('equal')
        
        # Adjust layout and save
        # 调整布局并保存
        plt.tight_layout()
        output_path = os.path.join(self.output_dir, 'category_importance_pie_chart.png')
        plt.savefig(output_path, dpi=300, bbox_inches='tight', facecolor='white')
        plt.close()
        print(f"Category importance pie chart saved: {output_path}")
    
    def create_category_comparison_chart(self):
        """
        Create category-wise driver comparison bar chart
        创建分类别驱动力对比条形图
        """
        # Create DataFrame
        # 创建数据框
        df = pd.DataFrame(self.category_data)
        
        # Create figure with subplots
        # 创建带子图的图形
        fig, ((ax1, ax2), (ax3, ax4)) = plt.subplots(2, 2, figsize=(15, 12))
        
        # Get colors
        # 获取颜色
        colors = [self.category_colors[cat] for cat in df['Category']]
        
        # Chart 1: Comprehensive Importance
        # 图表1：综合重要性
        bars1 = ax1.bar(df['Category'], df['Comprehensive Importance'], color=colors, alpha=0.8, edgecolor='black')
        ax1.set_title('Comprehensive Importance by Category', fontsize=12, fontweight='bold')
        ax1.set_ylabel('Comprehensive Importance', fontsize=10)
        ax1.tick_params(axis='x', rotation=45)
        
        # Add value labels
        # 添加数值标签
        for bar, value in zip(bars1, df['Comprehensive Importance']):
            ax1.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.01, 
                    f'{value:.3f}', ha='center', va='bottom', fontsize=9, fontweight='bold')
        
        # Chart 2: Percentage Distribution
        # 图表2：百分比分布
        bars2 = ax2.bar(df['Category'], df['Percentage (%)'], color=colors, alpha=0.8, edgecolor='black')
        ax2.set_title('Percentage Distribution by Category', fontsize=12, fontweight='bold')
        ax2.set_ylabel('Percentage (%)', fontsize=10)
        ax2.tick_params(axis='x', rotation=45)
        
        # Add value labels
        # 添加数值标签
        for bar, value in zip(bars2, df['Percentage (%)']):
            ax2.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.5, 
                    f'{value:.1f}%', ha='center', va='bottom', fontsize=9, fontweight='bold')
        
        # Chart 3: Variable Count
        # 图表3：变量数量
        bars3 = ax3.bar(df['Category'], df['Variable Count'], color=colors, alpha=0.8, edgecolor='black')
        ax3.set_title('Number of Variables by Category', fontsize=12, fontweight='bold')
        ax3.set_ylabel('Variable Count', fontsize=10)
        ax3.tick_params(axis='x', rotation=45)
        
        # Add value labels
        # 添加数值标签
        for bar, value in zip(bars3, df['Variable Count']):
            ax3.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.05, 
                    f'{value}', ha='center', va='bottom', fontsize=9, fontweight='bold')
        
        # Chart 4: Average Importance
        # 图表4：平均重要性
        bars4 = ax4.bar(df['Category'], df['Average Importance'], color=colors, alpha=0.8, edgecolor='black')
        ax4.set_title('Average Importance by Category', fontsize=12, fontweight='bold')
        ax4.set_ylabel('Average Importance', fontsize=10)
        ax4.tick_params(axis='x', rotation=45)
        
        # Add value labels
        # 添加数值标签
        for bar, value in zip(bars4, df['Average Importance']):
            ax4.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.005, 
                    f'{value:.3f}', ha='center', va='bottom', fontsize=9, fontweight='bold')
        
        # Main title
        # 主标题
        fig.suptitle('Category-wise Driver Factor Comparative Analysis\n(Standardized Expansion Model)', 
                    fontsize=16, fontweight='bold', y=0.98)
        
        # Adjust layout and save
        # 调整布局并保存
        plt.tight_layout()
        output_path = os.path.join(self.output_dir, 'category_comparison_analysis.png')
        plt.savefig(output_path, dpi=300, bbox_inches='tight', facecolor='white')
        plt.close()
        print(f"Category comparison chart saved: {output_path}")
    
    def create_comprehensive_dashboard(self):
        """
        Create comprehensive analysis dashboard
        创建综合分析仪表板
        """
        # Create figure with custom layout
        # 创建自定义布局的图形
        fig = plt.figure(figsize=(20, 12))
        
        # Define grid layout
        # 定义网格布局
        gs = fig.add_gridspec(2, 3, height_ratios=[1, 1], width_ratios=[2, 1.5, 1.5])
        
        # Individual factor importance (left panel)
        # 个体因子重要性（左面板）
        ax1 = fig.add_subplot(gs[:, 0])
        df_individual = pd.DataFrame(self.individual_data)
        colors_individual = [self.category_colors[cat] for cat in df_individual['Category']]
        
        bars = ax1.barh(range(len(df_individual)), df_individual['Importance'], 
                       color=colors_individual, alpha=0.8, edgecolor='black', linewidth=0.5)
        ax1.set_xlabel('Importance Value', fontsize=12, fontweight='bold')
        ax1.set_ylabel('Driver Factors', fontsize=12, fontweight='bold')
        ax1.set_title('Individual Driver Factor Importance Ranking', fontsize=14, fontweight='bold')
        ax1.set_yticks(range(len(df_individual)))
        ax1.set_yticklabels(df_individual['Driver Factor'], fontsize=10)
        
        # Add value labels
        # 添加数值标签
        for i, (bar, value) in enumerate(zip(bars, df_individual['Importance'])):
            ax1.text(value + 0.01, bar.get_y() + bar.get_height()/2, 
                    f'{value:.3f}', va='center', ha='left', fontsize=9)
        
        # Category pie chart (top right)
        # 类别饼图（右上）
        ax2 = fig.add_subplot(gs[0, 1])
        df_category = pd.DataFrame(self.category_data)
        colors_category = [self.category_colors[cat] for cat in df_category['Category']]
        
        wedges, texts, autotexts = ax2.pie(df_category['Percentage (%)'], 
                                          labels=df_category['Category'],
                                          colors=colors_category,
                                          autopct='%1.1f%%',
                                          startangle=90,
                                          textprops={'fontsize': 8})
        ax2.set_title('Category Distribution', fontsize=12, fontweight='bold')
        
        # Category comparison (bottom right)
        # 类别对比（右下）
        ax3 = fig.add_subplot(gs[1, 1])
        bars_comp = ax3.bar(df_category['Category'], df_category['Comprehensive Importance'], 
                           color=colors_category, alpha=0.8, edgecolor='black')
        ax3.set_title('Comprehensive Importance', fontsize=12, fontweight='bold')
        ax3.set_ylabel('Importance', fontsize=10)
        ax3.tick_params(axis='x', rotation=45, labelsize=8)
        
        # Summary statistics (far right)
        # 汇总统计（最右）
        ax4 = fig.add_subplot(gs[:, 2])
        ax4.axis('off')
        
        # Create summary text
        # 创建汇总文本
        summary_text = f"""
KEY FINDINGS

Top 3 Driver Factors:
1. Cumulative Expansion (1.000)
2. Total Population (0.184)
3. Annual Trend (0.068)

Category Rankings:
1. Temporal Effects (73.6%)
2. Population Factor (13.8%)
3. Location Factor (8.1%)
4. Climate Factor (5.9%)
5. Nighttime Light (4.3%)
6. Terrain Factor (4.2%)

Model Performance:
• Temporal effects dominate
• Strong path dependency
• Population as fundamental driver
• Geographic factors moderate

Policy Implications:
• Historical patterns matter
• Population planning crucial
• Infrastructure guidance needed
• Climate adaptation required
"""
        
        ax4.text(0.05, 0.95, summary_text, transform=ax4.transAxes, fontsize=10,
                verticalalignment='top', bbox=dict(boxstyle='round', facecolor='lightgray', alpha=0.8))
        
        # Main title
        # 主标题
        fig.suptitle('Driver Factor Analysis Comprehensive Dashboard\n(African Urban Expansion Study)', 
                    fontsize=18, fontweight='bold', y=0.98)
        
        # Adjust layout and save
        # 调整布局并保存
        plt.tight_layout()
        output_path = os.path.join(self.output_dir, 'comprehensive_analysis_dashboard.png')
        plt.savefig(output_path, dpi=300, bbox_inches='tight', facecolor='white')
        plt.close()
        print(f"Comprehensive dashboard saved: {output_path}")
    
    def generate_all_charts(self):
        """
        Generate all visualization charts
        生成所有可视化图表
        """
        print("Starting chart generation...")
        print("开始生成图表...")
        
        # Generate individual charts
        # 生成各个图表
        self.create_individual_importance_chart()
        self.create_category_pie_chart()
        self.create_category_comparison_chart()
        self.create_comprehensive_dashboard()
        
        print("\n" + "="*50)
        print("All charts generated successfully!")
        print(f"Output directory: {os.path.abspath(self.output_dir)}")
        print("所有图表生成完成！")
        print(f"输出目录：{os.path.abspath(self.output_dir)}")
        print("="*50)

def main():
    """
    Main function to run the visualization
    主函数运行可视化
    """
    # Create visualizer instance
    # 创建可视化器实例
    visualizer = DriverAnalysisVisualizerEN()
    
    # Generate all charts
    # 生成所有图表
    visualizer.generate_all_charts()

if __name__ == "__main__":
    main()