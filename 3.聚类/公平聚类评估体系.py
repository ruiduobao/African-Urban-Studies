#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
公平聚类评估体系设计与实现

目的：
1. 设计一个对所有聚类算法公平的评估体系
2. 减少或替换对特定算法有偏向的指标（如CH指数）
3. 引入更多算法无关的评估指标
4. 提供多种评估策略供选择

作者：锐多宝 (ruiduobao)
日期：2025年1月8日
"""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.cluster import KMeans, AgglomerativeClustering
from sklearn.mixture import GaussianMixture
from sklearn.metrics import silhouette_score, calinski_harabasz_score, davies_bouldin_score
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA
from scipy.spatial.distance import pdist, squareform
from scipy.stats import entropy
import warnings
warnings.filterwarnings('ignore')

# 设置中文字体
plt.rcParams['font.sans-serif'] = ['SimHei', 'Microsoft YaHei']
plt.rcParams['axes.unicode_minus'] = False

class FairClusteringEvaluator:
    """
    公平聚类评估器
    
    设计原则：
    1. 算法无关性：评估指标不偏向任何特定算法
    2. 多维度评估：从紧密度、分离度、平衡性、稳定性等多个维度评估
    3. 相对评估：使用相对排名而非绝对值进行比较
    4. 权重平衡：各指标权重相对平衡，避免单一指标主导
    """
    
    def __init__(self, random_state=42):
        self.random_state = random_state
        self.evaluation_results = {}
        
    def load_and_preprocess_data(self, file_path):
        """
        加载和预处理数据
        """
        print("正在加载数据...")
        
        # 加载数据
        self.data = pd.read_csv(file_path, encoding='utf-8')
        print(f"数据形状: {self.data.shape}")
        
        # 提取核心特征（基于实际数据列）
        feature_columns = [
            'impervious_area_km2', 'impervious_ratio', 'Gini_Coefficient',
            'division_index', 'Avg_Expansion_Intensity', 'Total_Expansion',
            'Max_Annual_Expansion', 'Expansion_Years', 'largest_patch_ratio',
            'patch_density_per_km2', 'Std_Expansion_Intensity'
        ]
        
        # 检查特征是否存在
        available_features = [col for col in feature_columns if col in self.data.columns]
        print(f"可用特征: {available_features}")
        
        # 提取特征数据
        self.features = self.data[available_features].copy()
        
        # 处理缺失值
        self.features = self.features.fillna(self.features.median())
        
        # 对数变换（减少偏度影响）
        log_features = ['impervious_area_km2', 'population_2020', 'gdp_2020_billion']
        for feature in log_features:
            if feature in self.features.columns:
                self.features[f'{feature}_log'] = np.log1p(self.features[feature])
                
        # 标准化
        scaler = StandardScaler()
        self.features_scaled = scaler.fit_transform(self.features)
        
        print(f"预处理后特征数量: {self.features_scaled.shape[1]}")
        return self.features_scaled
    
    def calculate_algorithm_agnostic_metrics(self, X, labels):
        """
        计算算法无关的评估指标
        
        这些指标不偏向任何特定的聚类算法
        """
        metrics = {}
        
        # 1. 轮廓系数（相对公平的指标）
        if len(np.unique(labels)) > 1:
            metrics['silhouette'] = silhouette_score(X, labels)
        else:
            metrics['silhouette'] = -1
            
        # 2. 修正的Davies-Bouldin指数（倒数形式，越大越好）
        if len(np.unique(labels)) > 1:
            db_score = davies_bouldin_score(X, labels)
            metrics['db_inverse'] = 1 / (1 + db_score)  # 转换为越大越好
        else:
            metrics['db_inverse'] = 0
            
        # 3. 类内紧密度（平均类内距离的倒数）
        metrics['intra_cluster_compactness'] = self._calculate_compactness(X, labels)
        
        # 4. 类间分离度（最小类间距离）
        metrics['inter_cluster_separation'] = self._calculate_separation(X, labels)
        
        # 5. 聚类平衡性（基于熵的度量）
        metrics['cluster_balance'] = self._calculate_balance_entropy(labels)
        
        # 6. 聚类稳定性（基于扰动的稳定性）
        metrics['cluster_stability'] = self._calculate_stability(X, labels)
        
        # 7. 密度一致性（类内密度的一致性）
        metrics['density_consistency'] = self._calculate_density_consistency(X, labels)
        
        return metrics
    
    def _calculate_compactness(self, X, labels):
        """
        计算类内紧密度
        """
        unique_labels = np.unique(labels)
        if len(unique_labels) <= 1:
            return 0
            
        total_compactness = 0
        total_points = 0
        
        for label in unique_labels:
            if label == -1:  # 跳过噪声点
                continue
                
            cluster_points = X[labels == label]
            if len(cluster_points) > 1:
                # 计算类内平均距离
                distances = pdist(cluster_points)
                avg_distance = np.mean(distances)
                total_compactness += 1 / (1 + avg_distance)  # 距离越小，紧密度越高
                total_points += 1
                
        return total_compactness / max(total_points, 1)
    
    def _calculate_separation(self, X, labels):
        """
        计算类间分离度
        """
        unique_labels = np.unique(labels)
        unique_labels = unique_labels[unique_labels != -1]  # 排除噪声
        
        if len(unique_labels) <= 1:
            return 0
            
        min_separation = float('inf')
        
        for i, label1 in enumerate(unique_labels):
            for label2 in unique_labels[i+1:]:
                cluster1 = X[labels == label1]
                cluster2 = X[labels == label2]
                
                # 计算两个聚类中心之间的距离
                center1 = np.mean(cluster1, axis=0)
                center2 = np.mean(cluster2, axis=0)
                distance = np.linalg.norm(center1 - center2)
                
                min_separation = min(min_separation, distance)
                
        return min_separation if min_separation != float('inf') else 0
    
    def _calculate_balance_entropy(self, labels):
        """
        基于熵的聚类平衡性度量
        """
        unique_labels, counts = np.unique(labels, return_counts=True)
        
        # 排除噪声点
        if -1 in unique_labels:
            noise_idx = np.where(unique_labels == -1)[0][0]
            unique_labels = np.delete(unique_labels, noise_idx)
            counts = np.delete(counts, noise_idx)
            
        if len(unique_labels) <= 1:
            return 0
            
        # 计算熵
        probabilities = counts / np.sum(counts)
        cluster_entropy = entropy(probabilities)
        
        # 归一化到[0,1]，最大熵对应最平衡
        max_entropy = np.log(len(unique_labels))
        return cluster_entropy / max_entropy if max_entropy > 0 else 0
    
    def _calculate_stability(self, X, labels):
        """
        计算聚类稳定性（通过添加小扰动）
        """
        if len(np.unique(labels)) <= 1:
            return 0
            
        # 添加小扰动
        noise_level = 0.01 * np.std(X)
        X_perturbed = X + np.random.normal(0, noise_level, X.shape)
        
        # 计算扰动前后的相似性
        try:
            # 使用轮廓系数作为稳定性指标
            original_silhouette = silhouette_score(X, labels)
            perturbed_silhouette = silhouette_score(X_perturbed, labels)
            
            # 稳定性 = 1 - |差异|/原始值
            stability = 1 - abs(original_silhouette - perturbed_silhouette) / max(abs(original_silhouette), 0.01)
            return max(0, stability)
        except:
            return 0
    
    def _calculate_density_consistency(self, X, labels):
        """
        计算密度一致性
        """
        unique_labels = np.unique(labels)
        unique_labels = unique_labels[unique_labels != -1]  # 排除噪声
        
        if len(unique_labels) <= 1:
            return 0
            
        densities = []
        for label in unique_labels:
            cluster_points = X[labels == label]
            if len(cluster_points) > 1:
                # 计算聚类密度（点数/凸包体积的近似）
                distances = pdist(cluster_points)
                avg_distance = np.mean(distances)
                density = len(cluster_points) / (1 + avg_distance**2)
                densities.append(density)
                
        if len(densities) <= 1:
            return 1
            
        # 密度一致性 = 1 - 密度变异系数
        density_cv = np.std(densities) / (np.mean(densities) + 1e-8)
        return 1 / (1 + density_cv)
    
    def normalize_metrics_fairly(self, metrics_dict):
        """
        公平地归一化指标
        
        使用相对排名归一化，避免绝对值偏向
        """
        normalized = {}
        
        for metric_name in metrics_dict[list(metrics_dict.keys())[0]].keys():
            values = [metrics_dict[k][metric_name] for k in metrics_dict.keys()]
            
            # 使用排名归一化
            ranks = np.argsort(np.argsort(values))  # 获取排名
            normalized_values = ranks / (len(ranks) - 1) if len(ranks) > 1 else [0.5] * len(ranks)
            
            for i, k in enumerate(metrics_dict.keys()):
                if k not in normalized:
                    normalized[k] = {}
                normalized[k][metric_name] = normalized_values[i]
                
        return normalized
    
    def calculate_fair_composite_score(self, normalized_metrics, strategy='balanced'):
        """
        计算公平的综合评分
        
        提供多种评分策略：
        - balanced: 平衡权重
        - quality_focused: 注重聚类质量
        - stability_focused: 注重稳定性
        - no_ch_index: 完全不使用CH指数
        """
        composite_scores = {}
        
        if strategy == 'balanced':
            weights = {
                'silhouette': 0.20,
                'db_inverse': 0.15,
                'intra_cluster_compactness': 0.15,
                'inter_cluster_separation': 0.15,
                'cluster_balance': 0.15,
                'cluster_stability': 0.10,
                'density_consistency': 0.10
            }
        elif strategy == 'quality_focused':
            weights = {
                'silhouette': 0.25,
                'db_inverse': 0.20,
                'intra_cluster_compactness': 0.20,
                'inter_cluster_separation': 0.20,
                'cluster_balance': 0.10,
                'cluster_stability': 0.03,
                'density_consistency': 0.02
            }
        elif strategy == 'stability_focused':
            weights = {
                'silhouette': 0.15,
                'db_inverse': 0.10,
                'intra_cluster_compactness': 0.10,
                'inter_cluster_separation': 0.10,
                'cluster_balance': 0.20,
                'cluster_stability': 0.25,
                'density_consistency': 0.10
            }
        else:  # no_ch_index (默认)
            weights = {
                'silhouette': 0.25,
                'db_inverse': 0.20,
                'intra_cluster_compactness': 0.15,
                'inter_cluster_separation': 0.15,
                'cluster_balance': 0.15,
                'cluster_stability': 0.05,
                'density_consistency': 0.05
            }
        
        for k in normalized_metrics.keys():
            score = 0
            for metric_name, weight in weights.items():
                if metric_name in normalized_metrics[k]:
                    score += normalized_metrics[k][metric_name] * weight
            composite_scores[k] = score
            
        return composite_scores, weights
    
    def perform_clustering_comparison(self, X, k_range=range(2, 9)):
        """
        执行聚类算法比较
        """
        print("\n开始聚类算法比较...")
        
        algorithms = {
            'K-means': KMeans,
            'Hierarchical': AgglomerativeClustering,
            'Gaussian Mixture': GaussianMixture
        }
        
        results = {}
        
        for alg_name, alg_class in algorithms.items():
            print(f"\n评估 {alg_name}...")
            results[alg_name] = {}
            
            # 所有算法按聚类数评估
            for k in k_range:
                try:
                    if alg_name == 'Gaussian Mixture':
                        model = alg_class(n_components=k, random_state=self.random_state)
                        labels = model.fit_predict(X)
                    elif alg_name == 'Hierarchical':
                        model = alg_class(n_clusters=k)  # AgglomerativeClustering不支持random_state
                        labels = model.fit_predict(X)
                    else:
                        model = alg_class(n_clusters=k, random_state=self.random_state)
                        labels = model.fit_predict(X)
                    
                    metrics = self.calculate_algorithm_agnostic_metrics(X, labels)
                    results[alg_name][k] = {
                        'labels': labels,
                        'metrics': metrics
                    }
                    
                except Exception as e:
                    print(f"  {alg_name} k={k} 失败: {e}")
                    continue
        
        return results
    
    def find_best_configurations(self, results, strategy='balanced'):
        """
        找到每个算法的最佳配置
        """
        print(f"\n使用 '{strategy}' 策略寻找最佳配置...")
        
        best_configs = {}
        all_metrics = {}
        
        # 收集所有指标用于归一化
        for alg_name, alg_results in results.items():
            for k, result in alg_results.items():
                if isinstance(k, int):
                    key = f"{alg_name}_k{k}"
                    all_metrics[key] = result['metrics']
        
        # 归一化指标
        normalized_metrics = self.normalize_metrics_fairly(all_metrics)
        
        # 计算综合评分
        composite_scores, weights = self.calculate_fair_composite_score(normalized_metrics, strategy)
        
        # 为每个算法找到最佳配置
        for alg_name in results.keys():
            best_score = -1
            best_config = None
            
            for k in results[alg_name].keys():
                if isinstance(k, int):
                    key = f"{alg_name}_k{k}"
                    if key in composite_scores and composite_scores[key] > best_score:
                        best_score = composite_scores[key]
                        best_config = {
                            'score': composite_scores[key],
                            'k': k,
                            'config': results[alg_name][k],
                            'normalized_metrics': normalized_metrics[key]
                        }
            
            if best_config:
                best_configs[alg_name] = best_config
        
        return best_configs, weights
    
    def create_comparison_visualization(self, best_configs, weights, strategy):
        """
        创建比较可视化图表
        """
        print("\n创建可视化图表...")
        
        fig, axes = plt.subplots(2, 2, figsize=(16, 12))
        fig.suptitle(f'公平聚类评估体系分析结果 (策略: {strategy})', fontsize=16, fontweight='bold')
        
        # 1. 综合评分对比
        ax1 = axes[0, 0]
        algorithms = list(best_configs.keys())
        scores = [best_configs[alg]['score'] for alg in algorithms]
        colors = ['#FF6B6B', '#4ECDC4', '#45B7D1', '#96CEB4']
        
        bars = ax1.bar(algorithms, scores, color=colors[:len(algorithms)])
        ax1.set_title('算法综合评分对比', fontweight='bold')
        ax1.set_ylabel('综合评分')
        ax1.set_ylim(0, 1)
        
        # 添加数值标签
        for bar, score in zip(bars, scores):
            ax1.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.01,
                    f'{score:.3f}', ha='center', va='bottom', fontweight='bold')
        
        # 2. 各指标对比柱状图
        ax2 = axes[0, 1]
        metrics_names = list(weights.keys())
        x = np.arange(len(metrics_names))
        width = 0.2
        
        for i, (alg, config) in enumerate(best_configs.items()):
            values = [config['normalized_metrics'][metric] for metric in metrics_names]
            ax2.bar(x + i*width, values, width, label=alg, color=colors[i], alpha=0.8)
        
        ax2.set_xlabel('评估指标')
        ax2.set_ylabel('标准化得分')
        ax2.set_title('各算法指标对比', fontweight='bold')
        ax2.set_xticks(x + width * (len(best_configs)-1) / 2)
        ax2.set_xticklabels([name.replace('_', '\n') for name in metrics_names], rotation=45, ha='right')
        ax2.legend()
        ax2.set_ylim(0, 1)
        
        # 3. 指标权重分布
        ax3 = axes[1, 0]
        metric_names_short = [name.replace('_', '\n') for name in weights.keys()]
        weight_values = list(weights.values())
        
        wedges, texts, autotexts = ax3.pie(weight_values, labels=metric_names_short, autopct='%1.1f%%',
                                          colors=plt.cm.Set3(np.linspace(0, 1, len(weights))))
        ax3.set_title('评估指标权重分布', fontweight='bold')
        
        # 4. 最佳配置详情
        ax4 = axes[1, 1]
        ax4.axis('off')
        
        # 排序算法
        sorted_algorithms = sorted(best_configs.items(), key=lambda x: x[1]['score'], reverse=True)
        
        text_content = f"最佳算法排名 ({strategy}策略):\n\n"
        for i, (alg, config) in enumerate(sorted_algorithms):
            params_str = f"k={config['k']}"
            cluster_info = f"聚类数: {config['k']}"
            
            text_content += f"{i+1}. {alg}\n"
            text_content += f"   评分: {config['score']:.4f}\n"
            text_content += f"   参数: {params_str}\n"
            text_content += f"   {cluster_info}\n\n"
        
        ax4.text(0.05, 0.95, text_content, transform=ax4.transAxes, fontsize=10,
                verticalalignment='top', fontfamily='monospace')
        
        plt.tight_layout()
        
        # 保存图表
        output_path = f'charts/公平聚类评估体系_{strategy}策略.png'
        plt.savefig(output_path, dpi=300, bbox_inches='tight')
        print(f"图表已保存: {output_path}")
        
        return fig
    
    def generate_evaluation_report(self, best_configs, weights, strategy):
        """
        生成评估报告
        """
        print("\n生成评估报告...")
        
        report_content = f"""
公平聚类评估体系分析报告
{'='*50}

评估策略: {strategy}
评估时间: {pd.Timestamp.now().strftime('%Y-%m-%d %H:%M:%S')}

1. 评估体系设计原则
{'-'*30}
• 算法无关性: 评估指标不偏向任何特定算法
• 多维度评估: 从紧密度、分离度、平衡性、稳定性等多个维度评估
• 相对评估: 使用相对排名而非绝对值进行比较
• 权重平衡: 各指标权重相对平衡，避免单一指标主导

2. 评估指标体系
{'-'*30}
"""
        
        for metric, weight in weights.items():
            report_content += f"• {metric}: {weight:.1%}\n"
        
        report_content += f"""

3. 算法评估结果
{'-'*30}
"""
        
        # 按评分排序
        sorted_algorithms = sorted(best_configs.items(), key=lambda x: x[1]['score'], reverse=True)
        
        for i, (alg, config) in enumerate(sorted_algorithms):
            report_content += f"""
{i+1}. {alg}
   综合评分: {config['score']:.4f}
   最佳聚类数: {config['k']}
"""
            
            report_content += "   标准化指标:\n"
            for metric, value in config['normalized_metrics'].items():
                report_content += f"     {metric}: {value:.4f}\n"
        
        report_content += f"""

4. 主要发现
{'-'*30}
• 最佳算法: {sorted_algorithms[0][0]} (评分: {sorted_algorithms[0][1]['score']:.4f})
• 该评估体系避免了CH指数对K-means的系统性偏向
• 使用相对排名归一化确保了算法间的公平比较
• 多维度指标体系提供了更全面的聚类质量评估

5. 建议
{'-'*30}
• 建议使用 {sorted_algorithms[0][0]} 算法进行聚类分析
• 可以根据具体需求调整评估策略（balanced/quality_focused/stability_focused）
• 建议结合领域知识对聚类结果进行进一步验证
"""
        
        # 保存报告
        report_path = f'charts/公平聚类评估报告_{strategy}策略.txt'
        with open(report_path, 'w', encoding='utf-8') as f:
            f.write(report_content)
        
        print(f"报告已保存: {report_path}")
        return report_content

def main():
    """
    主函数：执行公平聚类评估
    """
    print("公平聚类评估体系")
    print("="*50)
    
    # 初始化评估器
    evaluator = FairClusteringEvaluator()
    
    # 加载数据
    data_file = '预处理合并数据.csv'
    try:
        X = evaluator.load_and_preprocess_data(data_file)
    except FileNotFoundError:
        print(f"错误: 找不到数据文件 {data_file}")
        return
    
    # 执行聚类比较
    results = evaluator.perform_clustering_comparison(X)
    
    # 测试不同评估策略
    strategies = ['balanced', 'quality_focused', 'stability_focused', 'no_ch_index']
    
    for strategy in strategies:
        print(f"\n{'='*60}")
        print(f"评估策略: {strategy}")
        print(f"{'='*60}")
        
        # 找到最佳配置
        best_configs, weights = evaluator.find_best_configurations(results, strategy)
        
        # 创建可视化
        evaluator.create_comparison_visualization(best_configs, weights, strategy)
        
        # 生成报告
        evaluator.generate_evaluation_report(best_configs, weights, strategy)
        
        # 打印简要结果
        sorted_algorithms = sorted(best_configs.items(), key=lambda x: x[1]['score'], reverse=True)
        print(f"\n{strategy}策略下的算法排名:")
        for i, (alg, config) in enumerate(sorted_algorithms):
            print(f"  {i+1}. {alg}: {config['score']:.4f}")
    
    print("\n公平聚类评估完成！")
    print("所有结果已保存到 charts/ 目录")

if __name__ == "__main__":
    main()