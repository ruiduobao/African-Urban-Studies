#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
论文图表生成脚本（简化版）

功能说明：
1. 生成论文中的主要图表
2. 使用模拟数据创建示例图表
3. 统一图表样式和格式

作者：研究团队
日期：2025年
"""

import os
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from datetime import datetime
import warnings
warnings.filterwarnings('ignore')

# 设置全局图表样式
plt.rcParams['font.family'] = 'Arial'
plt.rcParams['font.size'] = 10
plt.rcParams['axes.linewidth'] = 1.2
plt.rcParams['axes.spines.top'] = False
plt.rcParams['axes.spines.right'] = False
plt.rcParams['xtick.direction'] = 'out'
plt.rcParams['ytick.direction'] = 'out'
plt.rcParams['figure.dpi'] = 300
sns.set_palette("husl")

class SimplePaperFigureGenerator:
    """
    简化版论文图表生成器
    """
    
    def __init__(self, output_dir="./paper_figures"):
        self.output_dir = output_dir
        self.figure_info = []
        
        # 创建输出目录
        os.makedirs(output_dir, exist_ok=True)
        
        print(f"论文图表将保存至: {os.path.abspath(output_dir)}")
        
    def generate_mock_data(self):
        """
        生成模拟数据用于图表创建
        """
        # 时间序列数据
        years = np.arange(1972, 2025)
        base_area = 1000
        growth_rates = np.random.normal(0.03, 0.01, len(years))
        growth_rates[:18] = np.random.normal(0.018, 0.005, 18)  # 1972-1990慢增长
        growth_rates[18:28] = np.random.normal(0.028, 0.008, 10)  # 1990-2000中等增长
        growth_rates[28:] = np.random.normal(0.043, 0.012, len(years)-28)  # 2000-2024快速增长
        
        cumulative_area = [base_area]
        for rate in growth_rates:
            cumulative_area.append(cumulative_area[-1] * (1 + rate))
        
        self.time_data = pd.DataFrame({
            'Year': years,
            'Total_Area': cumulative_area[1:],
            'Growth_Rate': growth_rates * 100
        })
        
        # 区域数据
        regions = ['North Africa', 'West Africa', 'East Africa', 'Central Africa', 'Southern Africa']
        region_data = {}
        for region in regions:
            base = np.random.uniform(200, 800)
            region_growth = np.random.normal(0.035, 0.015, len(years))
            region_cumulative = [base]
            for rate in region_growth:
                region_cumulative.append(region_cumulative[-1] * (1 + rate))
            region_data[region] = region_cumulative[1:]
        
        self.region_data = pd.DataFrame(region_data, index=years)
        
        # 聚类数据
        n_cities = 150
        self.cluster_data = pd.DataFrame({
            'City': [f'City_{i}' for i in range(n_cities)],
            'Cluster_Type': np.random.choice(['Steady Growth', 'Rapid Expansion', 'Explosive Growth'], 
                                           n_cities, p=[0.4, 0.35, 0.25]),
            'Total_Expansion': np.random.lognormal(3, 1, n_cities),
            'Annual_Growth_Rate': np.random.normal(3.5, 1.5, n_cities),
            'Gini_Coefficient': np.random.uniform(0.3, 0.8, n_cities),
            'Division_Index': np.random.uniform(0.1, 0.9, n_cities)
        })
        
        # 驱动力数据
        factors = ['Population Growth', 'GDP Per Capita', 'Distance to Coast', 
                  'Elevation', 'Precipitation', 'Road Density']
        importance = np.random.dirichlet(np.ones(len(factors)))
        
        self.driving_data = pd.DataFrame({
            'Factor': factors,
            'Importance': importance,
            'Category': ['Population', 'Economic', 'Geographic', 'Geographic', 'Climate', 'Infrastructure']
        })
        
    def generate_figure_1_temporal_trends(self):
        """
        生成图1：时间变化趋势图
        """
        print("\n正在生成图1：时间变化趋势图...")
        
        fig, ((ax1, ax2), (ax3, ax4)) = plt.subplots(2, 2, figsize=(16, 12))
        fig.suptitle('African Urban Expansion Temporal Analysis (1972-2024)', 
                     fontsize=16, fontweight='bold')
        
        # 1. 总体趋势图
        ax1.plot(self.time_data['Year'], self.time_data['Total_Area'], 
                linewidth=3, color='#2C3E50', marker='o', markersize=4)
        ax1.fill_between(self.time_data['Year'], self.time_data['Total_Area'], 
                        alpha=0.3, color='#3498DB')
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
        ax2.bar(self.time_data['Year'], self.time_data['Growth_Rate'], 
               color='#E74C3C', alpha=0.7, width=0.8)
        ax2.set_title('(b) Annual Growth Rate', fontsize=12, fontweight='bold')
        ax2.set_xlabel('Year')
        ax2.set_ylabel('Growth Rate (%)')
        ax2.grid(True, alpha=0.3)
        
        # 3. 区域对比图
        colors = ['#E74C3C', '#3498DB', '#2ECC71', '#F39C12', '#9B59B6']
        for i, (region, color) in enumerate(zip(self.region_data.columns, colors)):
            ax3.plot(self.region_data.index, self.region_data[region], 
                    linewidth=2.5, color=color, label=region, marker='o', markersize=3)
        
        ax3.set_title('(c) Regional Expansion Trends', fontsize=12, fontweight='bold')
        ax3.set_xlabel('Year')
        ax3.set_ylabel('Impervious Area (km²)')
        ax3.legend(loc='upper left', fontsize=9)
        ax3.grid(True, alpha=0.3)
        
        # 4. 累积增长图
        cumulative_growth = ((self.time_data['Total_Area'] - self.time_data['Total_Area'].iloc[0]) / 
                           self.time_data['Total_Area'].iloc[0] * 100)
        ax4.plot(self.time_data['Year'], cumulative_growth, 
                linewidth=3, color='#8E44AD', marker='s', markersize=4)
        ax4.fill_between(self.time_data['Year'], cumulative_growth, alpha=0.3, color='#8E44AD')
        ax4.set_title('(d) Cumulative Growth Since 1972', fontsize=12, fontweight='bold')
        ax4.set_xlabel('Year')
        ax4.set_ylabel('Cumulative Growth (%)')
        ax4.grid(True, alpha=0.3)
        
        plt.tight_layout()
        
        save_path = os.path.join(self.output_dir, "Figure_1_Temporal_Trends.png")
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        plt.close()
        
        self.figure_info.append({
            'figure_number': 'Figure 1',
            'title': 'Temporal Trends of Urban Expansion in Africa',
            'file_path': save_path
        })
        
        print("✓ 图1生成完成")
        
    def generate_figure_2_clustering_results(self):
        """
        生成图2：聚类分析结果图
        """
        print("\n正在生成图2：聚类分析结果图...")
        
        fig, ((ax1, ax2), (ax3, ax4)) = plt.subplots(2, 2, figsize=(16, 12))
        fig.suptitle('Urban Development Type Classification Results', 
                     fontsize=16, fontweight='bold')
        
        cluster_colors = {
            'Steady Growth': '#2ECC71',
            'Rapid Expansion': '#3498DB', 
            'Explosive Growth': '#E74C3C'
        }
        
        # 1. 聚类分布饼图
        cluster_counts = self.cluster_data['Cluster_Type'].value_counts()
        colors = [cluster_colors[cluster] for cluster in cluster_counts.index]
        
        wedges, texts, autotexts = ax1.pie(cluster_counts.values, 
                                          labels=[f'{cluster}\n(n={count}, {count/len(self.cluster_data)*100:.1f}%)' 
                                                 for cluster, count in cluster_counts.items()],
                                          autopct='', startangle=90, colors=colors)
        ax1.set_title('(a) Distribution of Urban Development Types', 
                     fontsize=12, fontweight='bold')
        
        # 2. 特征散点图
        for cluster in self.cluster_data['Cluster_Type'].unique():
            mask = self.cluster_data['Cluster_Type'] == cluster
            ax2.scatter(self.cluster_data[mask]['Total_Expansion'], 
                       self.cluster_data[mask]['Annual_Growth_Rate'],
                       c=cluster_colors[cluster], label=cluster, alpha=0.7, s=50)
        
        ax2.set_title('(b) Expansion Area vs Growth Rate', fontsize=12, fontweight='bold')
        ax2.set_xlabel('Total Expansion (km²)')
        ax2.set_ylabel('Annual Growth Rate (%)')
        ax2.legend()
        ax2.grid(True, alpha=0.3)
        
        # 3. 特征箱线图
        features = ['Total_Expansion', 'Annual_Growth_Rate', 'Gini_Coefficient']
        plot_data = []
        for feature in features:
            for cluster in self.cluster_data['Cluster_Type'].unique():
                cluster_data = self.cluster_data[self.cluster_data['Cluster_Type'] == cluster][feature]
                for value in cluster_data:
                    plot_data.append({
                        'Feature': feature.replace('_', ' '),
                        'Cluster': cluster,
                        'Value': value
                    })
        
        plot_df = pd.DataFrame(plot_data)
        sns.boxplot(data=plot_df, x='Feature', y='Value', hue='Cluster', ax=ax3,
                   palette=cluster_colors)
        ax3.set_title('(c) Feature Distribution by Cluster', fontsize=12, fontweight='bold')
        ax3.tick_params(axis='x', rotation=45)
        
        # 4. 聚类特征雷达图（简化为条形图）
        cluster_means = self.cluster_data.groupby('Cluster_Type')[features].mean()
        
        x = np.arange(len(features))
        width = 0.25
        
        for i, cluster in enumerate(cluster_means.index):
            ax4.bar(x + i*width, cluster_means.loc[cluster], width, 
                   label=cluster, color=cluster_colors[cluster], alpha=0.8)
        
        ax4.set_title('(d) Average Feature Values by Cluster', fontsize=12, fontweight='bold')
        ax4.set_xlabel('Features')
        ax4.set_ylabel('Average Value')
        ax4.set_xticks(x + width)
        ax4.set_xticklabels([f.replace('_', ' ') for f in features], rotation=45)
        ax4.legend()
        ax4.grid(True, alpha=0.3)
        
        plt.tight_layout()
        
        save_path = os.path.join(self.output_dir, "Figure_2_Clustering_Results.png")
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        plt.close()
        
        self.figure_info.append({
            'figure_number': 'Figure 2',
            'title': 'Urban Development Type Classification Results',
            'file_path': save_path
        })
        
        print("✓ 图2生成完成")
        
    def generate_figure_3_driving_forces(self):
        """
        生成图3：驱动力分析图
        """
        print("\n正在生成图3：驱动力分析图...")
        
        fig, ((ax1, ax2), (ax3, ax4)) = plt.subplots(2, 2, figsize=(16, 12))
        fig.suptitle('Driving Forces Analysis of African Urban Expansion', 
                     fontsize=16, fontweight='bold')
        
        factor_colors = {
            'Population': '#E74C3C',
            'Economic': '#3498DB',
            'Geographic': '#2ECC71',
            'Climate': '#1ABC9C',
            'Infrastructure': '#F39C12'
        }
        
        # 1. 特征重要性
        importance_df = self.driving_data.sort_values('Importance', ascending=True)
        colors = [factor_colors.get(cat, '#95A5A6') for cat in importance_df['Category']]
        
        bars = ax1.barh(range(len(importance_df)), importance_df['Importance'], 
                       color=colors, alpha=0.8)
        ax1.set_yticks(range(len(importance_df)))
        ax1.set_yticklabels(importance_df['Factor'])
        ax1.set_xlabel('Feature Importance')
        ax1.set_title('(a) Driving Factor Importance Ranking', fontsize=12, fontweight='bold')
        
        for i, (bar, importance) in enumerate(zip(bars, importance_df['Importance'])):
            ax1.text(importance + 0.01, i, f'{importance:.3f}', 
                    va='center', fontsize=9, fontweight='bold')
        
        # 2. 类别贡献度饼图
        category_importance = self.driving_data.groupby('Category')['Importance'].sum().sort_values(ascending=False)
        colors = [factor_colors.get(cat, '#95A5A6') for cat in category_importance.index]
        
        wedges, texts, autotexts = ax2.pie(category_importance.values, 
                                          labels=[f'{cat}\n({imp:.1%})' for cat, imp in category_importance.items()],
                                          autopct='', startangle=90, colors=colors)
        ax2.set_title('(b) Contribution by Factor Category', fontsize=12, fontweight='bold')
        
        # 3. 模拟相关性矩阵
        n_factors = len(self.driving_data)
        corr_matrix = np.random.uniform(-0.8, 0.8, (n_factors, n_factors))
        np.fill_diagonal(corr_matrix, 1.0)
        corr_matrix = (corr_matrix + corr_matrix.T) / 2  # 确保对称
        
        corr_df = pd.DataFrame(corr_matrix, 
                              index=self.driving_data['Factor'], 
                              columns=self.driving_data['Factor'])
        
        mask = np.triu(np.ones_like(corr_df, dtype=bool))
        sns.heatmap(corr_df, mask=mask, annot=True, cmap='RdBu_r', center=0,
                   square=True, ax=ax3, cbar_kws={"shrink": .8})
        ax3.set_title('(c) Correlation Matrix of Driving Factors', fontsize=12, fontweight='bold')
        
        # 4. 时间演变（模拟）
        years = np.arange(1990, 2025, 5)
        main_factors = importance_df.tail(3)['Factor'].tolist()
        
        for i, factor in enumerate(main_factors):
            # 生成模拟时间序列
            trend = np.random.normal(0.02, 0.01, len(years))
            values = np.cumsum(trend) + np.random.normal(0, 0.1, len(years))
            
            category = self.driving_data[self.driving_data['Factor'] == factor]['Category'].iloc[0]
            ax4.plot(years, values, linewidth=2.5, label=factor,
                    color=factor_colors.get(category, '#95A5A6'),
                    marker='o', markersize=4)
        
        ax4.set_title('(d) Temporal Evolution of Main Driving Factors', fontsize=12, fontweight='bold')
        ax4.set_xlabel('Year')
        ax4.set_ylabel('Standardized Factor Strength')
        ax4.legend()
        ax4.grid(True, alpha=0.3)
        ax4.axhline(y=0, color='black', linestyle='--', alpha=0.5)
        
        plt.tight_layout()
        
        save_path = os.path.join(self.output_dir, "Figure_3_Driving_Forces.png")
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        plt.close()
        
        self.figure_info.append({
            'figure_number': 'Figure 3',
            'title': 'Driving Forces Analysis of African Urban Expansion',
            'file_path': save_path
        })
        
        print("✓ 图3生成完成")
        
    def generate_all_figures(self):
        """
        生成所有论文图表
        """
        print("开始生成论文图表...")
        print("=" * 60)
        
        # 生成模拟数据
        self.generate_mock_data()
        
        # 生成图表
        self.generate_figure_1_temporal_trends()
        self.generate_figure_2_clustering_results()
        self.generate_figure_3_driving_forces()
        
        # 生成图表汇总
        self.create_figure_summary()
        
        print("\n" + "=" * 60)
        print("所有图表生成完成！")
        print(f"图表保存位置: {os.path.abspath(self.output_dir)}")
        
    def create_figure_summary(self):
        """
        创建图表汇总文档
        """
        summary_file = os.path.join(self.output_dir, "Figure_Summary.txt")
        
        with open(summary_file, 'w', encoding='utf-8') as f:
            f.write("PAPER FIGURES SUMMARY\n")
            f.write("=" * 50 + "\n\n")
            
            for fig_info in self.figure_info:
                f.write(f"{fig_info['figure_number']}: {fig_info['title']}\n")
                f.write(f"File: {os.path.basename(fig_info['file_path'])}\n")
                f.write("-" * 30 + "\n\n")
            
            f.write(f"\nGenerated on: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n")
            f.write(f"Total figures: {len(self.figure_info)}\n")
        
        print(f"✓ 图表汇总文档已保存至: {summary_file}")

# 使用示例
if __name__ == "__main__":
    # 创建图表生成器
    generator = SimplePaperFigureGenerator(output_dir="./paper_figures")
    
    # 生成所有图表
    generator.generate_all_figures()
    
    print("\n论文图表生成完成！")