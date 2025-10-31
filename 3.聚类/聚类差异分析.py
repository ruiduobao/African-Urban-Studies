#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
聚类差异深度分析脚本

目的：
1. 量化分析三个聚类在各特征维度上的差异程度
2. 识别区分度最低的特征，找出视觉差异不明显的原因
3. 计算聚类间的重叠度和分离度
4. 提供聚类优化建议（调整聚类数、特征选择、算法参数等）
5. 生成详细的分析报告和可视化结果

作者：锐多宝 (ruiduobao)
日期：2025年1月
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from scipy import stats
from sklearn.metrics import silhouette_score, calinski_harabasz_score, davies_bouldin_score
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA
from sklearn.cluster import KMeans
from sklearn.metrics.pairwise import pairwise_distances
import warnings
import logging
import os
from datetime import datetime

warnings.filterwarnings('ignore')

# 设置中文字体
plt.rcParams['font.sans-serif'] = ['SimHei', 'Microsoft YaHei']
plt.rcParams['axes.unicode_minus'] = False

# 配置日志
log_file = f'聚类差异分析_{datetime.now().strftime("%Y%m%d_%H%M%S")}.log'
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s - %(message)s',
    handlers=[
        logging.FileHandler(log_file, encoding='utf-8'),
        logging.StreamHandler()
    ]
)

# 输出目录
output_dir = '聚类差异分析结果'
os.makedirs(output_dir, exist_ok=True)

class ClusterDifferenceAnalyzer:
    """
    聚类差异分析器
    """
    
    def __init__(self):
        self.cluster_stats = None  # 聚类统计数据
        self.feature_importance = None  # 特征重要性数据
        self.cluster_means = None  # 聚类均值矩阵
        self.original_data = None  # 原始数据
        self.analysis_results = {}  # 分析结果
        
    def load_data(self):
        """
        加载聚类分析相关数据
        """
        logging.info("开始加载聚类分析数据...")
        
        try:
            # 加载聚类统计数据
            self.cluster_stats = pd.read_csv('表格数据/cluster_characteristics_statistics.csv')
            logging.info(f"成功加载聚类统计数据: {len(self.cluster_stats)} 条记录")
            
            # 加载特征重要性数据
            self.feature_importance = pd.read_csv('表格数据/feature_importance_analysis.csv')
            logging.info(f"成功加载特征重要性数据: {len(self.feature_importance)} 个特征")
            
            # 加载聚类均值矩阵
            self.cluster_means = pd.read_csv('表格数据/cluster_features_mean_matrix.csv')
            logging.info(f"成功加载聚类均值矩阵: {self.cluster_means.shape}")
            
            return True
            
        except Exception as e:
            logging.error(f"数据加载失败: {e}")
            return False
    
    def calculate_cluster_separation(self):
        """
        计算聚类间分离度
        """
        logging.info("计算聚类间分离度...")
        
        # 提取特征数据（排除Cluster_ID列）
        feature_data = self.cluster_means.drop('Cluster_ID', axis=1)
        
        # 计算聚类中心间的欧氏距离
        cluster_centers = feature_data.values
        distances = pairwise_distances(cluster_centers, metric='euclidean')
        
        # 计算平均分离度
        n_clusters = len(cluster_centers)
        total_distance = 0
        pair_count = 0
        
        separation_matrix = pd.DataFrame(distances, 
                                       index=[f'聚类{i+1}' for i in range(n_clusters)],
                                       columns=[f'聚类{i+1}' for i in range(n_clusters)])
        
        for i in range(n_clusters):
            for j in range(i+1, n_clusters):
                total_distance += distances[i, j]
                pair_count += 1
        
        avg_separation = total_distance / pair_count if pair_count > 0 else 0
        
        self.analysis_results['cluster_separation'] = {
            'separation_matrix': separation_matrix,
            'average_separation': avg_separation,
            'min_separation': np.min(distances[distances > 0]),
            'max_separation': np.max(distances)
        }
        
        logging.info(f"聚类平均分离度: {avg_separation:.4f}")
        logging.info(f"最小分离度: {np.min(distances[distances > 0]):.4f}")
        logging.info(f"最大分离度: {np.max(distances):.4f}")
        
        return separation_matrix, avg_separation
    
    def analyze_feature_discrimination(self):
        """
        分析特征区分度
        """
        logging.info("分析特征区分度...")
        
        feature_data = self.cluster_means.drop('Cluster_ID', axis=1)
        feature_names = feature_data.columns
        
        discrimination_scores = []
        
        for feature in feature_names:
            values = feature_data[feature].values
            
            # 计算变异系数（标准差/均值）
            mean_val = np.mean(values)
            std_val = np.std(values)
            cv = std_val / (abs(mean_val) + 1e-8)  # 避免除零
            
            # 计算范围比（最大值-最小值）/均值
            range_ratio = (np.max(values) - np.min(values)) / (abs(mean_val) + 1e-8)
            
            # 计算F统计量（方差分析）
            cluster_groups = []
            for cluster_id in [1, 2, 3]:
                cluster_data = self.cluster_stats[
                    (self.cluster_stats['Cluster_ID'] == cluster_id) & 
                    (self.cluster_stats['Feature_Name'] == feature)
                ]
                if not cluster_data.empty:
                    # 使用均值和标准差生成模拟数据点
                    mean = cluster_data['Mean'].iloc[0]
                    std = cluster_data['Std'].iloc[0]
                    count = cluster_data['Count'].iloc[0]
                    simulated_data = np.random.normal(mean, std, min(100, count))
                    cluster_groups.append(simulated_data)
            
            f_stat = 0
            if len(cluster_groups) == 3:
                try:
                    f_stat, _ = stats.f_oneway(*cluster_groups)
                    f_stat = f_stat if not np.isnan(f_stat) else 0
                except:
                    f_stat = 0
            
            # 综合区分度得分
            discrimination_score = cv * 0.3 + range_ratio * 0.3 + np.log1p(f_stat) * 0.4
            
            discrimination_scores.append({
                'Feature_Name': feature,
                'Coefficient_of_Variation': cv,
                'Range_Ratio': range_ratio,
                'F_Statistic': f_stat,
                'Discrimination_Score': discrimination_score,
                'Cluster1_Mean': values[0],
                'Cluster2_Mean': values[1],
                'Cluster3_Mean': values[2]
            })
        
        discrimination_df = pd.DataFrame(discrimination_scores)
        discrimination_df = discrimination_df.sort_values('Discrimination_Score', ascending=False)
        
        self.analysis_results['feature_discrimination'] = discrimination_df
        
        # 识别区分度最低的特征
        low_discrimination_features = discrimination_df.tail(10)
        
        logging.info("区分度最低的10个特征:")
        for _, row in low_discrimination_features.iterrows():
            logging.info(f"  {row['Feature_Name']}: {row['Discrimination_Score']:.4f}")
        
        return discrimination_df
    
    def calculate_cluster_overlap(self):
        """
        计算聚类重叠度
        """
        logging.info("计算聚类重叠度...")
        
        overlap_results = []
        
        # 获取所有特征名称
        feature_names = self.cluster_stats['Feature_Name'].unique()
        
        for feature in feature_names:
            feature_data = self.cluster_stats[self.cluster_stats['Feature_Name'] == feature]
            
            if len(feature_data) == 3:  # 确保三个聚类都有数据
                clusters = {}
                for _, row in feature_data.iterrows():
                    cluster_id = row['Cluster_ID']
                    clusters[cluster_id] = {
                        'mean': row['Mean'],
                        'std': row['Std'],
                        'min': row['Min'],
                        'max': row['Max'],
                        'q25': row['Q25'],
                        'q75': row['Q75']
                    }
                
                # 计算聚类间重叠度
                overlaps = []
                for i in [1, 2, 3]:
                    for j in [1, 2, 3]:
                        if i < j:
                            # 计算两个聚类的重叠区间
                            overlap_start = max(clusters[i]['min'], clusters[j]['min'])
                            overlap_end = min(clusters[i]['max'], clusters[j]['max'])
                            
                            if overlap_start < overlap_end:
                                overlap_length = overlap_end - overlap_start
                                total_range = max(clusters[i]['max'], clusters[j]['max']) - min(clusters[i]['min'], clusters[j]['min'])
                                overlap_ratio = overlap_length / total_range if total_range > 0 else 0
                            else:
                                overlap_ratio = 0
                            
                            overlaps.append(overlap_ratio)
                
                avg_overlap = np.mean(overlaps)
                
                overlap_results.append({
                    'Feature_Name': feature,
                    'Average_Overlap': avg_overlap,
                    'Cluster1_2_Overlap': overlaps[0] if len(overlaps) > 0 else 0,
                    'Cluster1_3_Overlap': overlaps[1] if len(overlaps) > 1 else 0,
                    'Cluster2_3_Overlap': overlaps[2] if len(overlaps) > 2 else 0
                })
        
        overlap_df = pd.DataFrame(overlap_results)
        overlap_df = overlap_df.sort_values('Average_Overlap', ascending=False)
        
        self.analysis_results['cluster_overlap'] = overlap_df
        
        # 识别重叠度最高的特征
        high_overlap_features = overlap_df.head(10)
        
        logging.info("重叠度最高的10个特征:")
        for _, row in high_overlap_features.iterrows():
            logging.info(f"  {row['Feature_Name']}: {row['Average_Overlap']:.4f}")
        
        return overlap_df
    
    def generate_improvement_suggestions(self):
        """
        生成聚类改进建议
        """
        logging.info("生成聚类改进建议...")
        
        suggestions = []
        
        # 基于分离度的建议
        avg_separation = self.analysis_results['cluster_separation']['average_separation']
        if avg_separation < 5.0:  # 阈值可调整
            suggestions.append({
                'category': '聚类分离度',
                'issue': f'聚类间平均分离度较低 ({avg_separation:.4f})',
                'suggestion': '考虑增加聚类数量（k=5或6）或使用不同的聚类算法（如DBSCAN、层次聚类）',
                'priority': 'high'
            })
        
        # 基于特征区分度的建议
        discrimination_df = self.analysis_results['feature_discrimination']
        low_discrimination_count = len(discrimination_df[discrimination_df['Discrimination_Score'] < 0.5])
        
        if low_discrimination_count > len(discrimination_df) * 0.3:
            suggestions.append({
                'category': '特征选择',
                'issue': f'有{low_discrimination_count}个特征区分度较低',
                'suggestion': '进行特征选择，移除区分度最低的特征，或使用PCA降维',
                'priority': 'medium'
            })
        
        # 基于重叠度的建议
        overlap_df = self.analysis_results['cluster_overlap']
        high_overlap_count = len(overlap_df[overlap_df['Average_Overlap'] > 0.7])
        
        if high_overlap_count > len(overlap_df) * 0.2:
            suggestions.append({
                'category': '聚类重叠',
                'issue': f'有{high_overlap_count}个特征在聚类间重叠度过高',
                'suggestion': '考虑使用非线性聚类方法或调整特征权重',
                'priority': 'medium'
            })
        
        # 基于特征重要性的建议
        if self.feature_importance is not None:
            top_features = self.feature_importance.head(10)['Feature_Name_CN'].tolist()
            suggestions.append({
                'category': '特征优化',
                'issue': '当前使用了所有特征进行聚类',
                'suggestion': f'考虑仅使用重要性最高的特征进行聚类: {", ".join(top_features[:5])}等',
                'priority': 'low'
            })
        
        # 算法参数建议
        suggestions.append({
            'category': '算法参数',
            'issue': '当前使用默认的K-means参数',
            'suggestion': '尝试调整K-means的初始化方法（k-means++）、最大迭代次数，或使用不同的距离度量',
            'priority': 'low'
        })
        
        self.analysis_results['improvement_suggestions'] = suggestions
        
        logging.info(f"生成了{len(suggestions)}条改进建议")
        
        return suggestions
    
    def create_visualizations(self):
        """
        创建可视化图表
        """
        logging.info("创建可视化图表...")
        
        # 1. 聚类分离度热力图
        plt.figure(figsize=(10, 8))
        separation_matrix = self.analysis_results['cluster_separation']['separation_matrix']
        sns.heatmap(separation_matrix, annot=True, cmap='YlOrRd', fmt='.4f')
        plt.title('聚类间分离度矩阵', fontsize=16, fontweight='bold')
        plt.tight_layout()
        plt.savefig(f'{output_dir}/聚类分离度矩阵.png', dpi=300, bbox_inches='tight')
        plt.close()
        
        # 2. 特征区分度排名
        plt.figure(figsize=(14, 10))
        discrimination_df = self.analysis_results['feature_discrimination']
        top_20_features = discrimination_df.head(20)
        
        plt.barh(range(len(top_20_features)), top_20_features['Discrimination_Score'])
        plt.yticks(range(len(top_20_features)), top_20_features['Feature_Name'], fontsize=10)
        plt.xlabel('区分度得分', fontsize=12)
        plt.title('特征区分度排名（前20名）', fontsize=16, fontweight='bold')
        plt.gca().invert_yaxis()
        plt.tight_layout()
        plt.savefig(f'{output_dir}/特征区分度排名.png', dpi=300, bbox_inches='tight')
        plt.close()
        
        # 3. 聚类重叠度分析
        plt.figure(figsize=(14, 10))
        overlap_df = self.analysis_results['cluster_overlap']
        top_20_overlap = overlap_df.head(20)
        
        plt.barh(range(len(top_20_overlap)), top_20_overlap['Average_Overlap'], color='coral')
        plt.yticks(range(len(top_20_overlap)), top_20_overlap['Feature_Name'], fontsize=10)
        plt.xlabel('平均重叠度', fontsize=12)
        plt.title('特征重叠度分析（重叠度最高的20个特征）', fontsize=16, fontweight='bold')
        plt.gca().invert_yaxis()
        plt.tight_layout()
        plt.savefig(f'{output_dir}/特征重叠度分析.png', dpi=300, bbox_inches='tight')
        plt.close()
        
        # 4. 综合分析雷达图
        fig, axes = plt.subplots(1, 3, figsize=(18, 6), subplot_kw=dict(projection='polar'))
        
        # 选择几个关键特征进行雷达图展示
        key_features = discrimination_df.head(8)['Feature_Name'].tolist()
        feature_data = self.cluster_means[self.cluster_means.columns.intersection(['Cluster_ID'] + key_features)]
        
        if len(key_features) > 0:
            # 标准化数据
            scaler = StandardScaler()
            normalized_data = feature_data.copy()
            normalized_data.iloc[:, 1:] = scaler.fit_transform(feature_data.iloc[:, 1:])
            
            angles = np.linspace(0, 2 * np.pi, len(key_features), endpoint=False).tolist()
            angles += angles[:1]  # 闭合雷达图
            
            colors = ['red', 'blue', 'green']
            cluster_names = ['聚类1', '聚类2', '聚类3']
            
            for i, (ax, color, name) in enumerate(zip(axes, colors, cluster_names)):
                values = normalized_data.iloc[i, 1:].tolist()
                values += values[:1]  # 闭合雷达图
                
                ax.plot(angles, values, 'o-', linewidth=2, label=name, color=color)
                ax.fill(angles, values, alpha=0.25, color=color)
                ax.set_xticks(angles[:-1])
                ax.set_xticklabels(key_features, fontsize=8)
                ax.set_title(name, fontsize=14, fontweight='bold')
                ax.grid(True)
        
        plt.tight_layout()
        plt.savefig(f'{output_dir}/聚类特征雷达图.png', dpi=300, bbox_inches='tight')
        plt.close()
        
        logging.info("可视化图表创建完成")
    
    def generate_report(self):
        """
        生成详细分析报告
        """
        logging.info("生成详细分析报告...")
        
        report_content = []
        report_content.append("# 聚类差异深度分析报告\n")
        report_content.append(f"生成时间: {datetime.now().strftime('%Y年%m月%d日 %H:%M:%S')}\n\n")
        
        # 1. 执行摘要
        report_content.append("## 1. 执行摘要\n")
        avg_separation = self.analysis_results['cluster_separation']['average_separation']
        discrimination_df = self.analysis_results['feature_discrimination']
        overlap_df = self.analysis_results['cluster_overlap']
        
        report_content.append(f"- **聚类分离度**: 平均分离度为 {avg_separation:.4f}，表明聚类间差异{'较小' if avg_separation < 5.0 else '适中'}\n")
        report_content.append(f"- **特征区分度**: {len(discrimination_df)} 个特征中，区分度最高的是 {discrimination_df.iloc[0]['Feature_Name']}\n")
        report_content.append(f"- **聚类重叠**: 平均重叠度最高的特征是 {overlap_df.iloc[0]['Feature_Name']} ({overlap_df.iloc[0]['Average_Overlap']:.4f})\n\n")
        
        # 2. 聚类分离度分析
        report_content.append("## 2. 聚类分离度分析\n")
        separation_matrix = self.analysis_results['cluster_separation']['separation_matrix']
        report_content.append("### 聚类间距离矩阵:\n")
        report_content.append(separation_matrix.to_string())
        report_content.append("\n\n")
        
        min_sep = self.analysis_results['cluster_separation']['min_separation']
        max_sep = self.analysis_results['cluster_separation']['max_separation']
        report_content.append(f"- 最小分离度: {min_sep:.4f}\n")
        report_content.append(f"- 最大分离度: {max_sep:.4f}\n")
        report_content.append(f"- 分离度变异系数: {(max_sep - min_sep) / avg_separation:.4f}\n\n")
        
        # 3. 特征区分度分析
        report_content.append("## 3. 特征区分度分析\n")
        report_content.append("### 区分度最高的10个特征:\n")
        top_10_discrimination = discrimination_df.head(10)
        for _, row in top_10_discrimination.iterrows():
            report_content.append(f"- {row['Feature_Name']}: {row['Discrimination_Score']:.4f}\n")
        
        report_content.append("\n### 区分度最低的10个特征:\n")
        bottom_10_discrimination = discrimination_df.tail(10)
        for _, row in bottom_10_discrimination.iterrows():
            report_content.append(f"- {row['Feature_Name']}: {row['Discrimination_Score']:.4f}\n")
        report_content.append("\n")
        
        # 4. 聚类重叠度分析
        report_content.append("## 4. 聚类重叠度分析\n")
        report_content.append("### 重叠度最高的10个特征:\n")
        top_10_overlap = overlap_df.head(10)
        for _, row in top_10_overlap.iterrows():
            report_content.append(f"- {row['Feature_Name']}: {row['Average_Overlap']:.4f}\n")
        report_content.append("\n")
        
        # 5. 改进建议
        report_content.append("## 5. 改进建议\n")
        suggestions = self.analysis_results['improvement_suggestions']
        
        for i, suggestion in enumerate(suggestions, 1):
            priority_text = {'high': '高', 'medium': '中', 'low': '低'}[suggestion['priority']]
            report_content.append(f"### 建议 {i} - {suggestion['category']} (优先级: {priority_text})\n")
            report_content.append(f"**问题**: {suggestion['issue']}\n")
            report_content.append(f"**建议**: {suggestion['suggestion']}\n\n")
        
        # 6. 具体实施方案
        report_content.append("## 6. 具体实施方案\n")
        report_content.append("### 方案一：调整聚类数量\n")
        report_content.append("- 尝试 k=5 或 k=6 进行聚类\n")
        report_content.append("- 使用肘部法则和轮廓系数确定最优聚类数\n\n")
        
        report_content.append("### 方案二：特征选择优化\n")
        report_content.append("- 移除区分度最低的特征\n")
        report_content.append("- 仅使用重要性最高的15-20个特征\n")
        report_content.append("- 考虑使用PCA降维\n\n")
        
        report_content.append("### 方案三：算法优化\n")
        report_content.append("- 尝试DBSCAN算法，自动确定聚类数\n")
        report_content.append("- 使用层次聚类，观察树状图确定最优切分点\n")
        report_content.append("- 调整K-means的初始化和距离度量\n\n")
        
        # 保存报告
        report_file = f'{output_dir}/聚类差异分析报告.md'
        with open(report_file, 'w', encoding='utf-8') as f:
            f.write(''.join(report_content))
        
        # 保存数据表格
        discrimination_df.to_csv(f'{output_dir}/特征区分度分析.csv', index=False, encoding='utf-8-sig')
        overlap_df.to_csv(f'{output_dir}/聚类重叠度分析.csv', index=False, encoding='utf-8-sig')
        separation_matrix.to_csv(f'{output_dir}/聚类分离度矩阵.csv', encoding='utf-8-sig')
        
        logging.info(f"分析报告已保存到: {report_file}")
        
        return report_file
    
    def run_analysis(self):
        """
        运行完整的聚类差异分析
        """
        logging.info("开始聚类差异深度分析...")
        
        # 1. 加载数据
        if not self.load_data():
            logging.error("数据加载失败，分析终止")
            return False
        
        # 2. 计算聚类分离度