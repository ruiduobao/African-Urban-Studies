#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
非洲城市扩张驱动力分析可视化

功能说明：
1. 生成驱动因子重要性排序图
2. 生成时变驱动力分析图
3. 生成空间异质性分析图
4. 生成驱动机制路径图

作者：研究团队
日期：2025年
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.ensemble import RandomForestRegressor
from sklearn.preprocessing import StandardScaler
import plotly.express as px
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import networkx as nx
from scipy import stats
import warnings
warnings.filterwarnings('ignore')

# 设置图表样式
plt.rcParams['font.sans-serif'] = ['Arial', 'DejaVu Sans']
plt.rcParams['axes.unicode_minus'] = False
sns.set_style("whitegrid")

class UrbanDrivingForceVisualizer:
    """
    城市扩张驱动力分析可视化器
    """
    
    def __init__(self, output_dir="./figures"):
        self.output_dir = output_dir
        self.factor_colors = {
            'Population': '#E74C3C',        # 红色 - 人口因子
            'Economic': '#3498DB',          # 蓝色 - 经济因子
            'Geographic': '#2ECC71',        # 绿色 - 地理因子
            'Infrastructure': '#F39C12',    # 橙色 - 基础设施
            'Policy': '#9B59B6',           # 紫色 - 政策因子
            'Climate': '#1ABC9C'           # 青色 - 气候因子
        }
        
    def plot_driving_factors_importance(self, panel_data_file, save_path=None):
        """
        绘制驱动因子重要性分析图
        
        参数:
            panel_data_file: 包含面板数据的CSV文件
            save_path: 图片保存路径
        """
        # 读取数据
        df = pd.read_csv(panel_data_file)
        
        # 创建图表
        fig, ((ax1, ax2), (ax3, ax4)) = plt.subplots(2, 2, figsize=(16, 12))
        fig.suptitle('Driving Forces Analysis of African Urban Expansion', 
                     fontsize=16, fontweight='bold')
        
        # 定义驱动因子
        driving_factors = {
            'Population_Growth': 'Population',
            'GDP_Per_Capita': 'Economic', 
            'Distance_to_Coast': 'Geographic',
            'Elevation': 'Geographic',
            'Precipitation': 'Climate',
            'Temperature': 'Climate',
            'Road_Density': 'Infrastructure',
            'Political_Stability': 'Policy'
        }
        
        # 1. 随机森林特征重要性
        available_factors = [f for f in driving_factors.keys() if f in df.columns]
        if available_factors and 'Urban_Expansion_Rate' in df.columns:
            # 准备数据
            X = df[available_factors].fillna(df[available_factors].mean())
            y = df['Urban_Expansion_Rate'].fillna(df['Urban_Expansion_Rate'].mean())
            
            # 训练随机森林模型
            rf = RandomForestRegressor(n_estimators=100, random_state=42)
            rf.fit(X, y)
            
            # 获取特征重要性
            importance_df = pd.DataFrame({
                'Factor': available_factors,
                'Importance': rf.feature_importances_,
                'Category': [driving_factors[f] for f in available_factors]
            }).sort_values('Importance', ascending=True)
            
            # 绘制特征重要性
            colors = [self.factor_colors.get(cat, '#95A5A6') for cat in importance_df['Category']]
            bars = ax1.barh(range(len(importance_df)), importance_df['Importance'], 
                           color=colors, alpha=0.8)
            
            ax1.set_yticks(range(len(importance_df)))
            ax1.set_yticklabels([f.replace('_', ' ') for f in importance_df['Factor']])
            ax1.set_xlabel('Feature Importance')
            ax1.set_title('(a) Random Forest Feature Importance', fontsize=12, fontweight='bold')
            
            # 添加数值标签
            for i, (bar, importance) in enumerate(zip(bars, importance_df['Importance'])):
                ax1.text(importance + 0.001, i, f'{importance:.3f}', 
                        va='center', fontsize=9, fontweight='bold')
            
            ax1.grid(True, alpha=0.3, axis='x')
        
        # 2. 相关性热力图
        if len(available_factors) > 1:
            # 计算相关性矩阵
            corr_data = df[available_factors + ['Urban_Expansion_Rate']].corr()
            
            # 绘制热力图
            mask = np.triu(np.ones_like(corr_data, dtype=bool))
            sns.heatmap(corr_data, mask=mask, annot=True, cmap='RdBu_r', center=0,
                       square=True, ax=ax2, cbar_kws={"shrink": .8})
            ax2.set_title('(b) Correlation Matrix of Driving Factors', 
                         fontsize=12, fontweight='bold')
        
        # 3. 驱动因子类别贡献度
        if available_factors:
            # 按类别汇总重要性
            category_importance = importance_df.groupby('Category')['Importance'].sum().sort_values(ascending=False)
            
            # 绘制饼图
            colors = [self.factor_colors.get(cat, '#95A5A6') for cat in category_importance.index]
            wedges, texts, autotexts = ax3.pie(category_importance.values, 
                                              labels=[f'{cat}\n({imp:.1%})' for cat, imp in category_importance.items()],
                                              autopct='', startangle=90, colors=colors)
            
            ax3.set_title('(c) Contribution by Factor Category', fontsize=12, fontweight='bold')
            
            # 美化饼图
            for text in texts:
                text.set_fontsize(10)
                text.set_fontweight('bold')
        
        # 4. 驱动强度时间变化
        if 'Year' in df.columns and available_factors:
            # 计算年度平均驱动强度
            yearly_factors = df.groupby('Year')[available_factors].mean()
            
            # 标准化数据以便比较
            scaler = StandardScaler()
            yearly_factors_scaled = pd.DataFrame(
                scaler.fit_transform(yearly_factors),
                index=yearly_factors.index,
                columns=yearly_factors.columns
            )
            
            # 选择主要因子绘制
            main_factors = importance_df.tail(4)['Factor'].tolist()  # 选择重要性最高的4个因子
            
            for factor in main_factors:
                if factor in yearly_factors_scaled.columns:
                    category = driving_factors.get(factor, 'Other')
                    ax4.plot(yearly_factors_scaled.index, yearly_factors_scaled[factor],
                            linewidth=2.5, label=factor.replace('_', ' '),
                            color=self.factor_colors.get(category, '#95A5A6'),
                            marker='o', markersize=4)
            
            ax4.set_title('(d) Temporal Evolution of Main Driving Factors', 
                         fontsize=12, fontweight='bold')
            ax4.set_xlabel('Year')
            ax4.set_ylabel('Standardized Factor Strength')
            ax4.legend(bbox_to_anchor=(1.05, 1), loc='upper left')
            ax4.grid(True, alpha=0.3)
            ax4.axhline(y=0, color='black', linestyle='--', alpha=0.5)
        
        plt.tight_layout()
        
        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
            print(f"驱动因子重要性图已保存至: {save_path}")
        
        plt.show()
        
    def plot_spatial_heterogeneity(self, spatial_data_file, save_path=None):
        """
        绘制空间异质性分析图
        
        参数:
            spatial_data_file: 包含空间数据的CSV文件
            save_path: 图片保存路径
        """
        # 读取数据
        df = pd.read_csv(spatial_data_file)
        
        # 创建图表
        fig, ((ax1, ax2), (ax3, ax4)) = plt.subplots(2, 2, figsize=(16, 12))
        fig.suptitle('Spatial Heterogeneity of Urban Expansion Driving Forces', 
                     fontsize=16, fontweight='bold')
        
        # 1. 区域驱动力差异
        if all(col in df.columns for col in ['Region', 'Population_Growth', 'GDP_Per_Capita']):
            # 按区域分组分析
            regional_data = df.groupby('Region')[['Population_Growth', 'GDP_Per_Capita', 
                                                'Urban_Expansion_Rate']].mean()
            
            # 绘制区域对比图
            x = np.arange(len(regional_data.index))
            width = 0.25
            
            bars1 = ax1.bar(x - width, regional_data['Population_Growth'], width, 
                           label='Population Growth', color=self.factor_colors['Population'], alpha=0.8)
            bars2 = ax1.bar(x, regional_data['GDP_Per_Capita']/1000, width,  # 缩放GDP数据
                           label='GDP per Capita (k$)', color=self.factor_colors['Economic'], alpha=0.8)
            bars3 = ax1.bar(x + width, regional_data['Urban_Expansion_Rate'], width,
                           label='Expansion Rate', color='#34495E', alpha=0.8)
            
            ax1.set_xlabel('Region')
            ax1.set_ylabel('Standardized Values')
            ax1.set_title('(a) Regional Differences in Driving Forces', fontsize=12, fontweight='bold')
            ax1.set_xticks(x)
            ax1.set_xticklabels(regional_data.index, rotation=45)
            ax1.legend()
            ax1.grid(True, alpha=0.3, axis='y')
        
        # 2. 城市规模与驱动力关系
        if all(col in df.columns for col in ['City_Size', 'Population_Growth', 'Urban_Expansion_Rate']):
            # 按城市规模分类
            df['Size_Category'] = pd.cut(df['City_Size'], bins=3, labels=['Small', 'Medium', 'Large'])
            
            # 绘制散点图
            for size_cat in df['Size_Category'].unique():
                if pd.notna(size_cat):
                    subset = df[df['Size_Category'] == size_cat]
                    ax2.scatter(subset['Population_Growth'], subset['Urban_Expansion_Rate'],
                               s=60, alpha=0.6, label=f'{size_cat} Cities')
            
            # 添加趋势线
            if not df['Population_Growth'].isna().all() and not df['Urban_Expansion_Rate'].isna().all():
                z = np.polyfit(df['Population_Growth'].dropna(), 
                              df['Urban_Expansion_Rate'].dropna(), 1)
                p = np.poly1d(z)
                ax2.plot(df['Population_Growth'].dropna().sort_values(), 
                        p(df['Population_Growth'].dropna().sort_values()), 
                        "r--", alpha=0.8, linewidth=2)
            
            ax2.set_xlabel('Population Growth Rate (%)')
            ax2.set_ylabel('Urban Expansion Rate (%)')
            ax2.set_title('(b) City Size vs Driving Forces', fontsize=12, fontweight='bold')
            ax2.legend()
            ax2.grid(True, alpha=0.3)
        
        # 3. 地理位置影响
        if all(col in df.columns for col in ['Distance_to_Coast', 'Elevation', 'Urban_Expansion_Rate']):
            # 创建地理因子的散点图
            scatter = ax3.scatter(df['Distance_to_Coast'], df['Elevation'], 
                                 c=df['Urban_Expansion_Rate'], s=50, alpha=0.6, 
                                 cmap='viridis')
            
            ax3.set_xlabel('Distance to Coast (km)')
            ax3.set_ylabel('Elevation (m)')
            ax3.set_title('(c) Geographic Factors vs Urban Expansion', fontsize=12, fontweight='bold')
            
            # 添加颜色条
            cbar = plt.colorbar(scatter, ax=ax3)
            cbar.set_label('Urban Expansion Rate (%)')
            ax3.grid(True, alpha=0.3)
        
        # 4. 驱动力组合模式
        if all(col in df.columns for col in ['Population_Growth', 'GDP_Per_Capita', 'Road_Density']):
            # 使用PCA降维可视化多维驱动力
            from sklearn.decomposition import PCA
            from sklearn.preprocessing import StandardScaler
            
            # 准备数据
            features = ['Population_Growth', 'GDP_Per_Capita', 'Road_Density']
            X = df[features].fillna(df[features].mean())
            
            # 标准化
            scaler = StandardScaler()
            X_scaled = scaler.fit_transform(X)
            
            # PCA降维
            pca = PCA(n_components=2)
            X_pca = pca.fit_transform(X_scaled)
            
            # 根据扩张率着色
            if 'Urban_Expansion_Rate' in df.columns:
                scatter = ax4.scatter(X_pca[:, 0], X_pca[:, 1], 
                                     c=df['Urban_Expansion_Rate'], s=50, alpha=0.6, 
                                     cmap='RdYlBu_r')
                
                # 添加颜色条
                cbar = plt.colorbar(scatter, ax=ax4)
                cbar.set_label('Urban Expansion Rate (%)')
            
            ax4.set_xlabel(f'PC1 ({pca.explained_variance_ratio_[0]:.1%} variance)')
            ax4.set_ylabel(f'PC2 ({pca.explained_variance_ratio_[1]:.1%} variance)')
            ax4.set_title('(d) PCA of Driving Force Combinations', fontsize=12, fontweight='bold')
            ax4.grid(True, alpha=0.3)
        
        plt.tight_layout()
        
        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
            print(f"空间异质性图已保存至: {save_path}")
        
        plt.show()
        
    def plot_temporal_dynamics(self, time_series_data_file, save_path=None):
        """
        绘制时变驱动力动态分析图
        
        参数:
            time_series_data_file: 包含时间序列数据的CSV文件
            save_path: 图片保存路径
        """
        # 读取数据
        df = pd.read_csv(time_series_data_file)
        
        # 创建图表
        fig, ((ax1, ax2), (ax3, ax4)) = plt.subplots(2, 2, figsize=(16, 12))
        fig.suptitle('Temporal Dynamics of Urban Expansion Driving Forces', 
                     fontsize=16, fontweight='bold')
        
        # 1. 滞后效应分析
        if all(col in df.columns for col in ['Year', 'Population_Growth', 'Urban_Expansion_Rate']):
            # 计算不同滞后期的相关性
            lags = range(0, 6)  # 0-5年滞后
            correlations = []
            
            for lag in lags:
                if lag == 0:
                    corr = df['Population_Growth'].corr(df['Urban_Expansion_Rate'])
                else:
                    # 创建滞后变量
                    df_lag = df.copy()
                    df_lag['Pop_Growth_Lag'] = df_lag['Population_Growth'].shift(lag)
                    corr = df_lag['Pop_Growth_Lag'].corr(df_lag['Urban_Expansion_Rate'])
                correlations.append(corr)
            
            # 绘制滞后效应
            ax1.bar(lags, correlations, color=self.factor_colors['Population'], alpha=0.8)
            ax1.set_xlabel('Lag Years')
            ax1.set_ylabel('Correlation Coefficient')
            ax1.set_title('(a) Lag Effects of Population Growth', fontsize=12, fontweight='bold')
            ax1.grid(True, alpha=0.3, axis='y')
            
            # 添加数值标签
            for i, corr in enumerate(correlations):
                if not np.isnan(corr):
                    ax1.text(i, corr + 0.01, f'{corr:.3f}', ha='center', va='bottom', 
                            fontweight='bold', fontsize=9)
        
        # 2. 驱动力强度时间演变
        if 'Year' in df.columns:
            driving_factors = ['Population_Growth', 'GDP_Per_Capita', 'Road_Density', 'Political_Stability']
            available_factors = [f for f in driving_factors if f in df.columns]
            
            if available_factors:
                # 计算年度平均值
                yearly_avg = df.groupby('Year')[available_factors].mean()
                
                # 标准化以便比较
                scaler = StandardScaler()
                yearly_scaled = pd.DataFrame(
                    scaler.fit_transform(yearly_avg),
                    index=yearly_avg.index,
                    columns=yearly_avg.columns
                )
                
                # 绘制时间序列
                for factor in available_factors:
                    category = 'Population' if 'Population' in factor else \
                              'Economic' if 'GDP' in factor else \
                              'Infrastructure' if 'Road' in factor else \
                              'Policy' if 'Political' in factor else 'Other'
                    
                    ax2.plot(yearly_scaled.index, yearly_scaled[factor],
                            linewidth=2.5, label=factor.replace('_', ' '),
                            color=self.factor_colors.get(category, '#95A5A6'),
                            marker='o', markersize=4)
                
                ax2.set_xlabel('Year')
                ax2.set_ylabel('Standardized Factor Strength')
                ax2.set_title('(b) Evolution of Driving Force Intensity', fontsize=12, fontweight='bold')
                ax2.legend(bbox_to_anchor=(1.05, 1), loc='upper left')
                ax2.grid(True, alpha=0.3)
                ax2.axhline(y=0, color='black', linestyle='--', alpha=0.5)
        
        # 3. 阶段性特征分析
        if 'Year' in df.columns and 'Urban_Expansion_Rate' in df.columns:
            # 将时间分为几个阶段
            year_range = df['Year'].max() - df['Year'].min()
            if year_range >= 20:
                # 分为4个阶段
                df['Period'] = pd.cut(df['Year'], bins=4, 
                                     labels=['1970s-1980s', '1990s', '2000s', '2010s+'])
                
                # 计算各阶段的平均扩张率
                period_expansion = df.groupby('Period')['Urban_Expansion_Rate'].agg(['mean', 'std'])
                
                # 绘制阶段对比
                x_pos = range(len(period_expansion.index))
                bars = ax3.bar(x_pos, period_expansion['mean'], 
                              yerr=period_expansion['std'], capsize=5,
                              color='#3498DB', alpha=0.8, error_kw={'linewidth': 2})
                
                ax3.set_xlabel('Time Period')
                ax3.set_ylabel('Average Urban Expansion Rate (%)')
                ax3.set_title('(c) Expansion Rate by Time Period', fontsize=12, fontweight='bold')
                ax3.set_xticks(x_pos)
                ax3.set_xticklabels(period_expansion.index, rotation=45)
                ax3.grid(True, alpha=0.3, axis='y')
                
                # 添加数值标签
                for i, (bar, mean_val) in enumerate(zip(bars, period_expansion['mean'])):
                    ax3.text(i, mean_val + period_expansion['std'].iloc[i] + 0.1, 
                            f'{mean_val:.1f}%', ha='center', va='bottom', 
                            fontweight='bold', fontsize=10)
        
        # 4. 驱动力交互效应
        if all(col in df.columns for col in ['Population_Growth', 'GDP_Per_Capita', 'Urban_Expansion_Rate']):
            # 创建交互项
            df['Pop_GDP_Interaction'] = df['Population_Growth'] * df['GDP_Per_Capita']
            
            # 绘制交互效应散点图
            scatter = ax4.scatter(df['Pop_GDP_Interaction'], df['Urban_Expansion_Rate'],
                                 s=50, alpha=0.6, c=df['Year'], cmap='viridis')
            
            # 添加趋势线
            if not df['Pop_GDP_Interaction'].isna().all():
                z = np.polyfit(df['Pop_GDP_Interaction'].dropna(), 
                              df['Urban_Expansion_Rate'].dropna(), 1)
                p = np.poly1d(z)
                x_trend = np.linspace(df['Pop_GDP_Interaction'].min(), 
                                     df['Pop_GDP_Interaction'].max(), 100)
                ax4.plot(x_trend, p(x_trend), "r--", alpha=0.8, linewidth=2)
            
            ax4.set_xlabel('Population-GDP Interaction')
            ax4.set_ylabel('Urban Expansion Rate (%)')
            ax4.set_title('(d) Interaction Effects of Driving Forces', fontsize=12, fontweight='bold')
            
            # 添加颜色条
            cbar = plt.colorbar(scatter, ax=ax4)
            cbar.set_label('Year')
            ax4.grid(True, alpha=0.3)
        
        plt.tight_layout()
        
        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
            print(f"时变动态图已保存至: {save_path}")
        
        plt.show()
        
    def plot_driving_mechanism_network(self, mechanism_data_file, save_path=None):
        """
        绘制驱动机制网络图
        
        参数:
            mechanism_data_file: 包含机制数据的CSV文件
            save_path: 图片保存路径
        """
        # 读取数据
        df = pd.read_csv(mechanism_data_file)
        
        # 创建图表
        fig, ((ax1, ax2), (ax3, ax4)) = plt.subplots(2, 2, figsize=(16, 12))
        fig.suptitle('Driving Mechanism Network Analysis', 
                     fontsize=16, fontweight='bold')
        
        # 1. 因子间相关性网络
        driving_factors = ['Population_Growth', 'GDP_Per_Capita', 'Distance_to_Coast', 
                          'Elevation', 'Road_Density', 'Political_Stability']
        available_factors = [f for f in driving_factors if f in df.columns]
        
        if len(available_factors) > 3:
            # 计算相关性矩阵
            corr_matrix = df[available_factors].corr()
            
            # 创建网络图
            G = nx.Graph()
            
            # 添加节点
            for factor in available_factors:
                G.add_node(factor)
            
            # 添加边（只保留强相关性）
            threshold = 0.3
            for i, factor1 in enumerate(available_factors):
                for j, factor2 in enumerate(available_factors):
                    if i < j and abs(corr_matrix.loc[factor1, factor2]) > threshold:
                        G.add_edge(factor1, factor2, 
                                  weight=abs(corr_matrix.loc[factor1, factor2]))
            
            # 绘制网络
            pos = nx.spring_layout(G, k=1, iterations=50)
            
            # 绘制节点
            node_colors = [self.factor_colors.get(
                'Population' if 'Population' in node else
                'Economic' if 'GDP' in node else
                'Geographic' if any(geo in node for geo in ['Distance', 'Elevation']) else
                'Infrastructure' if 'Road' in node else
                'Policy' if 'Political' in node else 'Other', '#95A5A6'
            ) for node in G.nodes()]
            
            nx.draw_networkx_nodes(G, pos, node_color=node_colors, 
                                  node_size=1000, alpha=0.8, ax=ax1)
            
            # 绘制边
            edges = G.edges()
            weights = [G[u][v]['weight'] for u, v in edges]
            nx.draw_networkx_edges(G, pos, width=[w*3 for w in weights], 
                                  alpha=0.6, edge_color='gray', ax=ax1)
            
            # 添加标签
            labels = {node: node.replace('_', '\n') for node in G.nodes()}
            nx.draw_networkx_labels(G, pos, labels, font_size=8, ax=ax1)
            
            ax1.set_title('(a) Factor Correlation Network', fontsize=12, fontweight='bold')
            ax1.axis('off')
        
        # 2. 驱动路径分析
        if all(col in df.columns for col in ['Population_Growth', 'GDP_Per_Capita', 'Urban_Expansion_Rate']):
            # 使用路径分析（简化版结构方程模型）
            from scipy.stats import pearsonr
            
            # 计算路径系数
            path_pop_gdp, _ = pearsonr(df['Population_Growth'].dropna(), 
                                      df['GDP_Per_Capita'].dropna())
            path_pop_expansion, _ = pearsonr(df['Population_Growth'].dropna(), 
                                           df['Urban_Expansion_Rate'].dropna())
            path_gdp_expansion, _ = pearsonr(df['GDP_Per_Capita'].dropna(), 
                                           df['Urban_Expansion_Rate'].dropna())
            
            # 创建路径图
            G_path = nx.DiGraph()
            G_path.add_edge('Population\nGrowth', 'GDP per\nCapita', weight=abs(path_pop_gdp))
            G_path.add_edge('Population\nGrowth', 'Urban\nExpansion', weight=abs(path_pop_expansion))
            G_path.add_edge('GDP per\nCapita', 'Urban\nExpansion', weight=abs(path_gdp_expansion))
            
            # 设置布局
            pos_path = {
                'Population\nGrowth': (0, 1),
                'GDP per\nCapita': (1, 1),
                'Urban\nExpansion': (0.5, 0)
            }
            
            # 绘制路径图
            nx.draw_networkx_nodes(G_path, pos_path, 
                                  node_color=['#E74C3C', '#3498DB', '#2ECC71'],
                                  node_size=2000, alpha=0.8, ax=ax2)
            
            # 绘制有向边
            for edge in G_path.edges():
                weight = G_path[edge[0]][edge[1]]['weight']
                nx.draw_networkx_edges(G_path, pos_path, [edge], 
                                      width=weight*5, alpha=0.7, 
                                      edge_color='darkblue', 
                                      arrowsize=20, ax=ax2)
                
                # 添加路径系数标签
                x1, y1 = pos_path[edge[0]]
                x2, y2 = pos_path[edge[1]]
                ax2.text((x1+x2)/2, (y1+y2)/2 + 0.1, f'{weight:.3f}', 
                        ha='center', va='center', fontweight='bold', 
                        bbox=dict(boxstyle='round', facecolor='white', alpha=0.8))
            
            nx.draw_networkx_labels(G_path, pos_path, font_size=10, 
                                   font_weight='bold', ax=ax2)
            
            ax2.set_title('(b) Causal Path Analysis', fontsize=12, fontweight='bold')
            ax2.axis('off')
        
        # 3. 驱动力层次结构
        if available_factors:
            # 使用聚类分析构建层次结构
            from scipy.cluster.hierarchy import dendrogram, linkage
            from scipy.spatial.distance import pdist
            
            # 计算因子间距离
            factor_data = df[available_factors].fillna(df[available_factors].mean())
            distances = pdist(factor_data.T, metric='correlation')
            
            # 进行层次聚类
            linkage_matrix = linkage(distances, method='ward')
            
            # 绘制树状图
            dendrogram(linkage_matrix, labels=[f.replace('_', ' ') for f in available_factors],
                      orientation='top', ax=ax3)
            
            ax3.set_title('(c) Hierarchical Clustering of Driving Factors', 
                         fontsize=12, fontweight='bold')
            ax3.tick_params(axis='x', rotation=45)
        
        # 4. 驱动效应强度矩阵
        if len(available_factors) > 2 and 'Urban_Expansion_Rate' in df.columns:
            # 计算每个因子对扩张的影响强度
            effects = []
            for factor in available_factors:
                # 使用简单线性回归计算效应
                factor_data = df[[factor, 'Urban_Expansion_Rate']].dropna()
                if len(factor_data) > 10:
                    slope, intercept, r_value, p_value, std_err = stats.linregress(
                        factor_data[factor], factor_data['Urban_Expansion_Rate'])
                    effects.append({
                        'Factor': factor,
                        'Effect_Size': abs(slope),
                        'R_squared': r_value**2,
                        'P_value': p_value
                    })
            
            if effects:
                effects_df = pd.DataFrame(effects)
                
                # 创建效应矩阵可视化
                effect_matrix = np.array([[row['Effect_Size'], row['R_squared'], 
                                         1-row['P_value']] for _, row in effects_df.iterrows()])
                
                im = ax4.imshow(effect_matrix.T, cmap='RdYlBu_r', aspect='auto')
                
                ax4.set_xticks(range(len(effects_df)))
                ax4.set_xticklabels([f.replace('_', ' ') for f in effects_df['Factor']], 
                                   rotation=45, ha='right')
                ax4.set_yticks(range(3))
                ax4.set_yticklabels(['Effect Size', 'R²', '1-P value'])
                ax4.set_title('(d) Driving Effect Intensity Matrix', 
                             fontsize=12, fontweight='bold')
                
                # 添加颜色条
                cbar = plt.colorbar(im, ax=ax4)
                cbar.set_label('Intensity')
                
                # 添加数值标签
                for i in range(len(effects_df)):
                    for j in range(3):
                        ax4.text(i, j, f'{effect_matrix[i, j]:.3f}', 
                                ha='center', va='center', fontweight='bold', 
                                color='white' if effect_matrix[i, j] > 0.5 else 'black')
        
        plt.tight_layout()
        
        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
            print(f"驱动机制网络图已保存至: {save_path}")
        
        plt.show()

# 使用示例
if __name__ == "__main__":
    # 创建可视化器实例
    visualizer = UrbanDrivingForceVisualizer()
    
    # 示例数据文件路径（需要根据实际情况调整）
    panel_data = "../4.驱动力分析/panel_data_results.csv"
    spatial_data = "../4.驱动力分析/spatial_analysis_results.csv"
    time_series_data = "../4.驱动力分析/time_series_results.csv"
    mechanism_data = "../4.驱动力分析/mechanism_analysis_results.csv"
    
    # 生成图表
    try:
        print("正在生成驱动因子重要性图...")
        visualizer.plot_driving_factors_importance(panel_data, "driving_factors_importance.png")
        
        print("正在生成空间异质性图...")
        visualizer.plot_spatial_heterogeneity(spatial_data, "spatial_heterogeneity.png")
        
        print("正在生成时变动态图...")
        visualizer.plot_temporal_dynamics(time_series_data, "temporal_dynamics.png")
        
        print("正在生成驱动机制网络图...")
        visualizer.plot_driving_mechanism_network(mechanism_data, "driving_mechanism_network.png")
        
        print("所有驱动力分析图表生成完成！")
        
    except FileNotFoundError as e:
        print(f"数据文件未找到: {e}")
        print("请确保数据文件路径正确，或使用模拟数据进行测试")
    except Exception as e:
        print(f"生成图表时出错: {e}")