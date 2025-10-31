#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
非洲城市扩张聚类分析可视化

功能说明：
1. 生成城市发展类型聚类结果图
2. 生成特征分布对比图
3. 生成聚类验证图表
4. 生成典型城市案例分析图

作者：研究团队
日期：2025年
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.decomposition import PCA
from sklearn.manifold import TSNE
import plotly.express as px
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import warnings
warnings.filterwarnings('ignore')

# 设置图表样式
plt.rcParams['font.sans-serif'] = ['Arial', 'DejaVu Sans']
plt.rcParams['axes.unicode_minus'] = False
sns.set_style("whitegrid")

class UrbanClusteringVisualizer:
    """
    城市聚类分析可视化器
    """
    
    def __init__(self, output_dir="./figures"):
        self.output_dir = output_dir
        self.cluster_colors = {
            'Steady Growth': '#2ECC71',      # 绿色
            'Rapid Expansion': '#3498DB',    # 蓝色
            'Explosive Growth': '#E74C3C'    # 红色
        }
        self.cluster_markers = {
            'Steady Growth': 'o',
            'Rapid Expansion': 's', 
            'Explosive Growth': '^'
        }
        
    def plot_cluster_overview(self, cluster_data_file, save_path=None):
        """
        绘制聚类结果总览图
        
        参数:
            cluster_data_file: 包含聚类结果的CSV文件
            save_path: 图片保存路径
        """
        # 读取数据
        df = pd.read_csv(cluster_data_file)
        
        # 创建图表
        fig, ((ax1, ax2), (ax3, ax4)) = plt.subplots(2, 2, figsize=(16, 12))
        fig.suptitle('African Urban Development Clustering Analysis', 
                     fontsize=16, fontweight='bold')
        
        # 1. 聚类分布饼图
        cluster_counts = df['Cluster_Type'].value_counts()
        colors = [self.cluster_colors.get(cluster, '#95A5A6') for cluster in cluster_counts.index]
        
        wedges, texts, autotexts = ax1.pie(cluster_counts.values, 
                                          labels=[f'{cluster}\n(n={count}, {count/len(df)*100:.1f}%)' 
                                                 for cluster, count in cluster_counts.items()],
                                          autopct='', startangle=90, colors=colors)
        ax1.set_title('(a) Distribution of Urban Development Types', 
                     fontsize=12, fontweight='bold')
        
        # 美化饼图
        for text in texts:
            text.set_fontsize(10)
            text.set_fontweight('bold')
        
        # 2. PCA降维可视化
        if all(col in df.columns for col in ['Total_Expansion', 'Peak_Year', 'Gini_Coefficient', 'Division_Index']):
            features = ['Total_Expansion', 'Peak_Year', 'Gini_Coefficient', 'Division_Index']
            X = df[features].fillna(df[features].mean())
            
            # 标准化
            from sklearn.preprocessing import StandardScaler
            scaler = StandardScaler()
            X_scaled = scaler.fit_transform(X)
            
            # PCA降维
            pca = PCA(n_components=2)
            X_pca = pca.fit_transform(X_scaled)
            
            # 绘制PCA结果
            for cluster in df['Cluster_Type'].unique():
                mask = df['Cluster_Type'] == cluster
                ax2.scatter(X_pca[mask, 0], X_pca[mask, 1], 
                           c=self.cluster_colors.get(cluster, '#95A5A6'),
                           marker=self.cluster_markers.get(cluster, 'o'),
                           s=50, alpha=0.7, label=cluster)
            
            ax2.set_title('(b) PCA Visualization of Clusters', fontsize=12, fontweight='bold')
            ax2.set_xlabel(f'PC1 ({pca.explained_variance_ratio_[0]:.1%} variance)')
            ax2.set_ylabel(f'PC2 ({pca.explained_variance_ratio_[1]:.1%} variance)')
            ax2.legend()
            ax2.grid(True, alpha=0.3)
        
        # 3. 特征对比雷达图（使用箱线图代替）
        if 'Cluster_Type' in df.columns:
            # 选择关键特征进行对比
            key_features = ['Total_Expansion', 'Annual_Growth_Rate', 'Gini_Coefficient', 'Division_Index']
            available_features = [f for f in key_features if f in df.columns]
            
            if available_features:
                # 创建箱线图数据
                plot_data = []
                for feature in available_features:
                    for cluster in df['Cluster_Type'].unique():
                        cluster_data = df[df['Cluster_Type'] == cluster][feature].dropna()
                        for value in cluster_data:
                            plot_data.append({
                                'Feature': feature,
                                'Cluster': cluster,
                                'Value': value
                            })
                
                plot_df = pd.DataFrame(plot_data)
                
                # 绘制箱线图
                sns.boxplot(data=plot_df, x='Feature', y='Value', hue='Cluster', ax=ax3,
                           palette=self.cluster_colors)
                ax3.set_title('(c) Feature Distribution by Cluster', fontsize=12, fontweight='bold')
                ax3.set_xlabel('Features')
                ax3.set_ylabel('Normalized Values')
                ax3.tick_params(axis='x', rotation=45)
                ax3.legend(title='Cluster Type')
        
        # 4. 时间演变图
        if 'Peak_Year' in df.columns:
            # 计算每个聚类的峰值年份分布
            for cluster in df['Cluster_Type'].unique():
                cluster_data = df[df['Cluster_Type'] == cluster]['Peak_Year'].dropna()
                if not cluster_data.empty:
                    ax4.hist(cluster_data, bins=20, alpha=0.6, 
                            color=self.cluster_colors.get(cluster, '#95A5A6'),
                            label=f'{cluster} (median: {cluster_data.median():.0f})',
                            density=True)
            
            ax4.set_title('(d) Peak Expansion Year Distribution', fontsize=12, fontweight='bold')
            ax4.set_xlabel('Peak Year')
            ax4.set_ylabel('Density')
            ax4.legend()
            ax4.grid(True, alpha=0.3)
        
        plt.tight_layout()
        
        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
            print(f"聚类总览图已保存至: {save_path}")
        
        plt.show()
        
    def plot_cluster_characteristics(self, cluster_data_file, save_path=None):
        """
        绘制聚类特征详细对比图
        
        参数:
            cluster_data_file: 包含聚类结果的CSV文件
            save_path: 图片保存路径
        """
        # 读取数据
        df = pd.read_csv(cluster_data_file)
        
        # 创建图表
        fig, axes = plt.subplots(2, 3, figsize=(18, 12))
        fig.suptitle('Detailed Characteristics of Urban Development Clusters', 
                     fontsize=16, fontweight='bold')
        
        axes = axes.flatten()
        
        # 特征列表
        features = [
            ('Total_Expansion', 'Total Expansion Area (km²)', 0),
            ('Annual_Growth_Rate', 'Annual Growth Rate (%)', 1),
            ('Gini_Coefficient', 'Temporal Concentration (Gini)', 2),
            ('Division_Index', 'Spatial Fragmentation (Division Index)', 3),
            ('LEI_Infilling', 'Infilling Development (%)', 4),
            ('LEI_Edge', 'Edge Expansion (%)', 5)
        ]
        
        for i, (feature, title, ax_idx) in enumerate(features):
            if feature in df.columns:
                # 创建小提琴图
                parts = axes[ax_idx].violinplot([df[df['Cluster_Type'] == cluster][feature].dropna().values 
                                               for cluster in df['Cluster_Type'].unique()],
                                              positions=range(len(df['Cluster_Type'].unique())),
                                              showmeans=True, showmedians=True)
                
                # 设置颜色
                for j, cluster in enumerate(df['Cluster_Type'].unique()):
                    parts['bodies'][j].set_facecolor(self.cluster_colors.get(cluster, '#95A5A6'))
                    parts['bodies'][j].set_alpha(0.7)
                
                axes[ax_idx].set_title(title, fontsize=11, fontweight='bold')
                axes[ax_idx].set_xticks(range(len(df['Cluster_Type'].unique())))
                axes[ax_idx].set_xticklabels([cluster.replace(' ', '\n') 
                                            for cluster in df['Cluster_Type'].unique()], 
                                           fontsize=9)
                axes[ax_idx].grid(True, alpha=0.3)
                
                # 添加统计信息
                for j, cluster in enumerate(df['Cluster_Type'].unique()):
                    cluster_data = df[df['Cluster_Type'] == cluster][feature].dropna()
                    if not cluster_data.empty:
                        mean_val = cluster_data.mean()
                        axes[ax_idx].text(j, mean_val, f'{mean_val:.2f}', 
                                        ha='center', va='bottom', fontweight='bold', fontsize=8)
        
        plt.tight_layout()
        
        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
            print(f"聚类特征图已保存至: {save_path}")
        
        plt.show()
        
    def plot_lei_analysis(self, lei_data_file, save_path=None):
        """
        绘制LEI（景观扩张指数）分析图
        
        参数:
            lei_data_file: 包含LEI数据的CSV文件
            save_path: 图片保存路径
        """
        # 读取数据
        df = pd.read_csv(lei_data_file)
        
        # 创建图表
        fig, ((ax1, ax2), (ax3, ax4)) = plt.subplots(2, 2, figsize=(16, 12))
        fig.suptitle('Landscape Expansion Index (LEI) Analysis by Cluster', 
                     fontsize=16, fontweight='bold')
        
        # 1. LEI类型分布堆叠柱状图
        if all(col in df.columns for col in ['Cluster_Type', 'LEI_Infilling', 'LEI_Edge', 'LEI_Outlying']):
            lei_summary = df.groupby('Cluster_Type')[['LEI_Infilling', 'LEI_Edge', 'LEI_Outlying']].mean()
            
            lei_summary.plot(kind='bar', stacked=True, ax=ax1, 
                           color=['#3498DB', '#2ECC71', '#E74C3C'], alpha=0.8)
            ax1.set_title('(a) Average LEI Type Distribution by Cluster', 
                         fontsize=12, fontweight='bold')
            ax1.set_ylabel('Percentage (%)')
            ax1.set_xlabel('Cluster Type')
            ax1.legend(['Infilling', 'Edge Expansion', 'Outlying'], loc='upper right')
            ax1.tick_params(axis='x', rotation=45)
            
            # 添加数值标签
            for i, cluster in enumerate(lei_summary.index):
                cumulative = 0
                for j, lei_type in enumerate(['LEI_Infilling', 'LEI_Edge', 'LEI_Outlying']):
                    value = lei_summary.loc[cluster, lei_type]
                    if value > 5:  # 只显示大于5%的标签
                        ax1.text(i, cumulative + value/2, f'{value:.0f}%', 
                                ha='center', va='center', fontweight='bold', fontsize=9)
                    cumulative += value
        
        # 2. LEI时间演变图
        if 'Year' in df.columns:
            # 按年份和聚类类型计算LEI平均值
            yearly_lei = df.groupby(['Year', 'Cluster_Type'])[['LEI_Infilling', 'LEI_Edge', 'LEI_Outlying']].mean().reset_index()
            
            for cluster in df['Cluster_Type'].unique():
                cluster_data = yearly_lei[yearly_lei['Cluster_Type'] == cluster]
                if not cluster_data.empty:
                    ax2.plot(cluster_data['Year'], cluster_data['LEI_Edge'], 
                            linewidth=2.5, label=f'{cluster} - Edge',
                            color=self.cluster_colors.get(cluster, '#95A5A6'),
                            linestyle='-', marker='o', markersize=4)
                    ax2.plot(cluster_data['Year'], cluster_data['LEI_Outlying'], 
                            linewidth=2, label=f'{cluster} - Outlying',
                            color=self.cluster_colors.get(cluster, '#95A5A6'),
                            linestyle='--', marker='s', markersize=3)
            
            ax2.set_title('(b) LEI Evolution Over Time', fontsize=12, fontweight='bold')
            ax2.set_xlabel('Year')
            ax2.set_ylabel('LEI Percentage (%)')
            ax2.legend(bbox_to_anchor=(1.05, 1), loc='upper left')
            ax2.grid(True, alpha=0.3)
        
        # 3. LEI散点图矩阵
        if all(col in df.columns for col in ['LEI_Infilling', 'LEI_Edge', 'LEI_Outlying']):
            # 创建三元图的近似表示
            for cluster in df['Cluster_Type'].unique():
                cluster_data = df[df['Cluster_Type'] == cluster]
                ax3.scatter(cluster_data['LEI_Edge'], cluster_data['LEI_Outlying'],
                           c=self.cluster_colors.get(cluster, '#95A5A6'),
                           marker=self.cluster_markers.get(cluster, 'o'),
                           s=50, alpha=0.6, label=cluster)
            
            ax3.set_title('(c) Edge vs Outlying Development', fontsize=12, fontweight='bold')
            ax3.set_xlabel('Edge Expansion (%)')
            ax3.set_ylabel('Outlying Development (%)')
            ax3.legend()
            ax3.grid(True, alpha=0.3)
            
            # 添加对角线
            max_val = max(df['LEI_Edge'].max(), df['LEI_Outlying'].max())
            ax3.plot([0, max_val], [0, max_val], 'k--', alpha=0.5, linewidth=1)
        
        # 4. LEI多样性指数
        if all(col in df.columns for col in ['LEI_Infilling', 'LEI_Edge', 'LEI_Outlying']):
            # 计算Shannon多样性指数
            def shannon_diversity(row):
                proportions = np.array([row['LEI_Infilling'], row['LEI_Edge'], row['LEI_Outlying']]) / 100
                proportions = proportions[proportions > 0]  # 移除0值
                if len(proportions) == 0:
                    return 0
                return -np.sum(proportions * np.log(proportions))
            
            df['LEI_Diversity'] = df.apply(shannon_diversity, axis=1)
            
            # 绘制多样性指数箱线图
            diversity_data = [df[df['Cluster_Type'] == cluster]['LEI_Diversity'].dropna().values 
                            for cluster in df['Cluster_Type'].unique()]
            
            bp = ax4.boxplot(diversity_data, labels=[cluster.replace(' ', '\n') 
                                                   for cluster in df['Cluster_Type'].unique()],
                           patch_artist=True)
            
            # 设置颜色
            for i, (patch, cluster) in enumerate(zip(bp['boxes'], df['Cluster_Type'].unique())):
                patch.set_facecolor(self.cluster_colors.get(cluster, '#95A5A6'))
                patch.set_alpha(0.7)
            
            ax4.set_title('(d) LEI Diversity Index by Cluster', fontsize=12, fontweight='bold')
            ax4.set_ylabel('Shannon Diversity Index')
            ax4.grid(True, alpha=0.3)
        
        plt.tight_layout()
        
        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
            print(f"LEI分析图已保存至: {save_path}")
        
        plt.show()
        
    def plot_case_studies(self, case_data_file, save_path=None):
        """
        绘制典型城市案例分析图
        
        参数:
            case_data_file: 包含典型城市数据的CSV文件
            save_path: 图片保存路径
        """
        # 读取数据
        df = pd.read_csv(case_data_file)
        
        # 创建图表
        fig, axes = plt.subplots(3, 3, figsize=(18, 15))
        fig.suptitle('Case Studies: Representative Cities from Each Cluster', 
                     fontsize=16, fontweight='bold')
        
        # 为每个聚类选择代表性城市
        representative_cities = {}
        for cluster in df['Cluster_Type'].unique():
            cluster_data = df[df['Cluster_Type'] == cluster]
            if not cluster_data.empty:
                # 选择最接近聚类中心的城市
                representative_cities[cluster] = cluster_data.iloc[0]['City_Name']
        
        plot_idx = 0
        for cluster, city in representative_cities.items():
            if plot_idx < 9:  # 最多显示9个案例
                city_data = df[df['City_Name'] == city].iloc[0]
                
                row = plot_idx // 3
                col = plot_idx % 3
                ax = axes[row, col]
                
                # 绘制城市扩张时间序列
                if 'Year' in df.columns and 'Annual_Area' in df.columns:
                    city_time_series = df[df['City_Name'] == city]
                    ax.plot(city_time_series['Year'], city_time_series['Annual_Area'],
                           linewidth=3, color=self.cluster_colors.get(cluster, '#95A5A6'),
                           marker='o', markersize=4)
                    ax.fill_between(city_time_series['Year'], city_time_series['Annual_Area'],
                                   alpha=0.3, color=self.cluster_colors.get(cluster, '#95A5A6'))
                
                ax.set_title(f'{city}\n({cluster})', fontsize=11, fontweight='bold')
                ax.set_xlabel('Year')
                ax.set_ylabel('Urban Area (km²)')
                ax.grid(True, alpha=0.3)
                
                # 添加关键统计信息
                if all(col in city_data.index for col in ['Total_Expansion', 'Peak_Year', 'Annual_Growth_Rate']):
                    info_text = f"Total: {city_data['Total_Expansion']:.1f} km²\n"
                    info_text += f"Peak: {city_data['Peak_Year']:.0f}\n"
                    info_text += f"Growth: {city_data['Annual_Growth_Rate']:.1f}%/yr"
                    
                    ax.text(0.02, 0.98, info_text, transform=ax.transAxes, 
                           verticalalignment='top', fontsize=9,
                           bbox=dict(boxstyle='round', facecolor='white', alpha=0.8))
                
                plot_idx += 1
        
        # 隐藏未使用的子图
        for i in range(plot_idx, 9):
            row = i // 3
            col = i % 3
            axes[row, col].set_visible(False)
        
        plt.tight_layout()
        
        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
            print(f"案例分析图已保存至: {save_path}")
        
        plt.show()
        
    def create_interactive_cluster_plot(self, cluster_data_file, save_path=None):
        """
        创建交互式聚类可视化图
        
        参数:
            cluster_data_file: 包含聚类结果的CSV文件
            save_path: HTML文件保存路径
        """
        # 读取数据
        df = pd.read_csv(cluster_data_file)
        
        # 创建交互式散点图
        if all(col in df.columns for col in ['Total_Expansion', 'Annual_Growth_Rate', 'Cluster_Type']):
            fig = px.scatter(df, x='Total_Expansion', y='Annual_Growth_Rate', 
                           color='Cluster_Type', size='Gini_Coefficient',
                           hover_data=['City_Name', 'Peak_Year', 'Division_Index'],
                           title='Interactive Clustering Analysis of African Cities',
                           labels={
                               'Total_Expansion': 'Total Expansion Area (km²)',
                               'Annual_Growth_Rate': 'Annual Growth Rate (%)',
                               'Cluster_Type': 'Development Type'
                           },
                           color_discrete_map=self.cluster_colors)
            
            fig.update_layout(
                width=1000,
                height=600,
                title_font_size=16,
                showlegend=True
            )
            
            if save_path:
                fig.write_html(save_path)
                print(f"交互式图表已保存至: {save_path}")
            
            fig.show()

# 使用示例
if __name__ == "__main__":
    # 创建可视化器实例
    visualizer = UrbanClusteringVisualizer()
    
    # 示例数据文件路径（需要根据实际情况调整）
    cluster_data = "../3.聚类/clustering_results.csv"
    lei_data = "../1.数据处理和数据提取/计算LEI/lei_results.csv"
    case_data = "representative_cities.csv"
    
    # 生成图表
    try:
        print("正在生成聚类总览图...")
        visualizer.plot_cluster_overview(cluster_data, "cluster_overview.png")
        
        print("正在生成聚类特征图...")
        visualizer.plot_cluster_characteristics(cluster_data, "cluster_characteristics.png")
        
        print("正在生成LEI分析图...")
        visualizer.plot_lei_analysis(lei_data, "lei_analysis.png")
        
        print("正在生成案例分析图...")
        visualizer.plot_case_studies(case_data, "case_studies.png")
        
        print("正在生成交互式图表...")
        visualizer.create_interactive_cluster_plot(cluster_data, "interactive_clusters.html")
        
        print("所有聚类分析图表生成完成！")
        
    except FileNotFoundError as e:
        print(f"数据文件未找到: {e}")
        print("请确保数据文件路径正确，或使用模拟数据进行测试")
    except Exception as e:
        print(f"生成图表时出错: {e}")