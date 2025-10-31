# -*- coding: utf-8 -*-
"""
聚类算法偏向性分析与修复脚本
目的：分析和修复现有评分方法对K-means的系统性偏向问题

发现的问题：
1. CH指数对K-means有天然优势（基于方差比，K-means优化目标一致）
2. 现有评分方法权重分配不合理
3. 缺乏对算法特性的公平考虑
4. 评价指标选择存在偏向性

修复策略：
1. 减少CH指数权重或使用替代指标
2. 增加算法无关的评价指标
3. 设计更公平的综合评分体系
4. 考虑算法特性的差异化评估

作者：锐多宝 (ruiduobao)
日期：2025-01-17
版本：v1.0
"""

import os
import sys
import time
import logging
from datetime import datetime
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.cluster import KMeans, AgglomerativeClustering
from sklearn.mixture import GaussianMixture
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import (
    silhouette_score, calinski_harabasz_score, davies_bouldin_score,
    adjusted_rand_score, normalized_mutual_info_score
)
from sklearn.neighbors import NearestNeighbors
from scipy.spatial.distance import pdist, squareform
from scipy.stats import entropy
import warnings
warnings.filterwarnings('ignore')

# 设置中文字体
plt.rcParams['font.sans-serif'] = ['SimHei', 'Microsoft YaHei']
plt.rcParams['axes.unicode_minus'] = False

# ==================== 配置参数 ====================

INPUT_DATA_PATH = r"f:\BaiduSyncdisk\论文\非洲城市发展和驱动力分析\代码\基于GISA不透水面分析_2025.07.16\3.聚类\预处理合并数据.csv"
OUTPUT_DIR = r"f:\BaiduSyncdisk\论文\非洲城市发展和驱动力分析\代码\基于GISA不透水面分析_2025.07.16\3.聚类"
CHART_DIR = os.path.join(OUTPUT_DIR, "charts")
LOG_DIR = os.path.join(OUTPUT_DIR, "logs")

# 确保输出目录存在
os.makedirs(CHART_DIR, exist_ok=True)
os.makedirs(LOG_DIR, exist_ok=True)

# ==================== 日志配置 ====================

def setup_logging():
    """
    设置日志记录系统
    """
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    log_file = os.path.join(LOG_DIR, f"algorithm_bias_analysis_{timestamp}.log")
    
    logging.basicConfig(
        level=logging.INFO,
        format='%(asctime)s - %(levelname)s - %(message)s',
        handlers=[
            logging.FileHandler(log_file, encoding='utf-8'),
            logging.StreamHandler(sys.stdout)
        ]
    )
    
    return log_file

# ==================== 数据准备 ====================

def load_and_prepare_data():
    """
    加载和准备数据
    """
    logging.info("加载数据...")
    
    try:
        df = pd.read_csv(INPUT_DATA_PATH, encoding='utf-8')
        logging.info(f"成功加载数据，共 {len(df)} 个样本")
        return df
    except Exception as e:
        logging.error(f"数据加载失败: {e}")
        return None

def extract_features_for_bias_analysis(df):
    """
    提取特征用于偏向性分析
    """
    logging.info("提取特征用于偏向性分析...")
    
    features = []
    feature_names = []
    
    # 核心特征列表（简化，避免特征工程偏向）
    core_features = {
        'Gini_Coefficient': '基尼系数',
        'division_index': '空间分离度',
        'Total_Expansion': '总扩张量',
        'largest_patch_ratio': '最大斑块比例',
        'Avg_Expansion_Intensity': '平均扩张强度',
        'impervious_area_km2': '不透水面面积',
        'patch_density_per_km2': '斑块密度'
    }
    
    for col, name in core_features.items():
        if col in df.columns:
            if col in ['Total_Expansion', 'impervious_area_km2', 'patch_density_per_km2']:
                # 对数变换
                feature_data = np.log1p(df[col].fillna(0))
                feature_names.append(f'{name}(对数)')
            else:
                feature_data = df[col].fillna(df[col].median())
                feature_names.append(name)
            features.append(feature_data)
    
    if features:
        feature_df = pd.DataFrame(np.column_stack(features), columns=feature_names)
        logging.info(f"提取了 {len(feature_names)} 个特征: {feature_names}")
        return feature_df
    else:
        logging.error("未能提取到任何特征")
        return None

# ==================== 算法无关的评价指标 ====================

def calculate_algorithm_agnostic_metrics(X, labels):
    """
    计算算法无关的评价指标
    """
    metrics = {}
    
    # 1. 轮廓系数（相对公平）
    if len(np.unique(labels)) > 1:
        metrics['silhouette'] = silhouette_score(X, labels)
    else:
        metrics['silhouette'] = -1
    
    # 2. 修正的DB指数（算法无关）
    if len(np.unique(labels)) > 1:
        metrics['db_score'] = davies_bouldin_score(X, labels)
    else:
        metrics['db_score'] = float('inf')
    
    # 3. 聚类紧密度（算法无关）
    cluster_compactness = []
    for cluster_id in np.unique(labels):
        if cluster_id == -1:  # 跳过噪声点
            continue
        cluster_points = X[labels == cluster_id]
        if len(cluster_points) > 1:
            distances = pdist(cluster_points)
            cluster_compactness.append(np.mean(distances))
    
    metrics['avg_compactness'] = np.mean(cluster_compactness) if cluster_compactness else float('inf')
    
    # 4. 聚类分离度（算法无关）
    cluster_centers = []
    for cluster_id in np.unique(labels):
        if cluster_id == -1:  # 跳过噪声点
            continue
        cluster_points = X[labels == cluster_id]
        if len(cluster_points) > 0:
            cluster_centers.append(np.mean(cluster_points, axis=0))
    
    if len(cluster_centers) > 1:
        center_distances = pdist(cluster_centers)
        metrics['avg_separation'] = np.mean(center_distances)
    else:
        metrics['avg_separation'] = 0
    
    # 5. 聚类平衡性（算法无关）
    cluster_counts = np.bincount(labels[labels >= 0])  # 排除噪声点
    if len(cluster_counts) > 1:
        metrics['balance_score'] = np.std(cluster_counts) / np.mean(cluster_counts)
    else:
        metrics['balance_score'] = 0
    
    # 6. 聚类熵（多样性指标）
    cluster_probs = cluster_counts / np.sum(cluster_counts)
    metrics['cluster_entropy'] = entropy(cluster_probs)
    
    return metrics

def calculate_biased_metrics(X, labels):
    """
    计算可能存在偏向的传统指标
    """
    metrics = {}
    
    # CH指数（对K-means有利）
    if len(np.unique(labels)) > 1:
        metrics['ch_score'] = calinski_harabasz_score(X, labels)
    else:
        metrics['ch_score'] = 0
    
    return metrics

# ==================== 聚类算法实现 ====================

def perform_kmeans_clustering(X, n_clusters_range):
    """
    执行K-means聚类
    """
    logging.info("执行K-means聚类...")
    results = []
    
    for n_clusters in n_clusters_range:
        kmeans = KMeans(n_clusters=n_clusters, random_state=42, n_init=10, max_iter=300)
        labels = kmeans.fit_predict(X)
        
        # 计算评价指标
        agnostic_metrics = calculate_algorithm_agnostic_metrics(X, labels)
        biased_metrics = calculate_biased_metrics(X, labels)
        
        result = {
            'algorithm': 'K-means',
            'n_clusters': n_clusters,
            'labels': labels,
            **agnostic_metrics,
            **biased_metrics
        }
        
        results.append(result)
        
        logging.info(f"K-means (k={n_clusters}): 轮廓系数={agnostic_metrics['silhouette']:.3f}, "
                    f"CH指数={biased_metrics['ch_score']:.1f}, DB指数={agnostic_metrics['db_score']:.3f}")
    
    return results

def perform_hierarchical_clustering(X, n_clusters_range):
    """
    执行层次聚类
    """
    logging.info("执行层次聚类...")
    results = []
    
    for n_clusters in n_clusters_range:
        hierarchical = AgglomerativeClustering(n_clusters=n_clusters, linkage='ward')
        labels = hierarchical.fit_predict(X)
        
        # 计算评价指标
        agnostic_metrics = calculate_algorithm_agnostic_metrics(X, labels)
        biased_metrics = calculate_biased_metrics(X, labels)
        
        result = {
            'algorithm': 'Hierarchical',
            'n_clusters': n_clusters,
            'labels': labels,
            **agnostic_metrics,
            **biased_metrics
        }
        
        results.append(result)
        
        logging.info(f"层次聚类 (k={n_clusters}): 轮廓系数={agnostic_metrics['silhouette']:.3f}, "
                    f"CH指数={biased_metrics['ch_score']:.1f}, DB指数={agnostic_metrics['db_score']:.3f}")
    
    return results

def perform_gaussian_mixture_clustering(X, n_clusters_range):
    """
    执行高斯混合模型聚类
    """
    logging.info("执行高斯混合模型聚类...")
    results = []
    
    for n_clusters in n_clusters_range:
        gmm = GaussianMixture(n_components=n_clusters, random_state=42, max_iter=200)
        labels = gmm.fit_predict(X)
        
        # 计算评价指标
        agnostic_metrics = calculate_algorithm_agnostic_metrics(X, labels)
        biased_metrics = calculate_biased_metrics(X, labels)
        
        result = {
            'algorithm': 'Gaussian Mixture',
            'n_clusters': n_clusters,
            'labels': labels,
            **agnostic_metrics,
            **biased_metrics
        }
        
        results.append(result)
        
        logging.info(f"高斯混合 (k={n_clusters}): 轮廓系数={agnostic_metrics['silhouette']:.3f}, "
                    f"CH指数={biased_metrics['ch_score']:.1f}, DB指数={agnostic_metrics['db_score']:.3f}")
    
    return results

# DBSCAN算法已移除

# ==================== 公平评分方法 ====================

def calculate_fair_comprehensive_score(results):
    """
    计算公平的综合评分（减少偏向性）
    """
    logging.info("计算公平的综合评分...")
    
    # 提取所有指标
    all_silhouette = []
    all_db = []
    all_compactness = []
    all_separation = []
    all_balance = []
    all_entropy = []
    
    for result in results:
        if 'silhouette' in result and result['silhouette'] > -1:
            all_silhouette.append(result['silhouette'])
        if 'db_score' in result and result['db_score'] != float('inf'):
            all_db.append(result['db_score'])
        if 'avg_compactness' in result and result['avg_compactness'] != float('inf'):
            all_compactness.append(result['avg_compactness'])
        if 'avg_separation' in result:
            all_separation.append(result['avg_separation'])
        if 'balance_score' in result:
            all_balance.append(result['balance_score'])
        if 'cluster_entropy' in result:
            all_entropy.append(result['cluster_entropy'])
    
    # 计算归一化参数
    sil_min, sil_max = min(all_silhouette) if all_silhouette else (0, 1), max(all_silhouette) if all_silhouette else (0, 1)
    db_min, db_max = min(all_db) if all_db else (0, 1), max(all_db) if all_db else (0, 1)
    comp_min, comp_max = min(all_compactness) if all_compactness else (0, 1), max(all_compactness) if all_compactness else (0, 1)
    sep_min, sep_max = min(all_separation) if all_separation else (0, 1), max(all_separation) if all_separation else (0, 1)
    
    # 为每个结果计算公平评分
    for result in results:
        # 归一化指标
        if sil_max > sil_min and 'silhouette' in result:
            norm_sil = (result['silhouette'] - sil_min) / (sil_max - sil_min)
        else:
            norm_sil = 0.5
        
        if db_max > db_min and 'db_score' in result and result['db_score'] != float('inf'):
            norm_db = 1 - (result['db_score'] - db_min) / (db_max - db_min)  # 越小越好
        else:
            norm_db = 0.5
        
        if comp_max > comp_min and 'avg_compactness' in result and result['avg_compactness'] != float('inf'):
            norm_comp = 1 - (result['avg_compactness'] - comp_min) / (comp_max - comp_min)  # 越小越好
        else:
            norm_comp = 0.5
        
        if sep_max > sep_min and 'avg_separation' in result:
            norm_sep = (result['avg_separation'] - sep_min) / (sep_max - sep_min)  # 越大越好
        else:
            norm_sep = 0.5
        
        # 平衡性惩罚
        if 'balance_score' in result:
            norm_balance = np.exp(-result['balance_score'])  # 指数惩罚
        else:
            norm_balance = 0.5
        
        # 噪声点惩罚（仅对DBSCAN）
        noise_penalty = 1.0
        if 'noise_ratio' in result:
            noise_penalty = 1 - result['noise_ratio']
        
        # 公平综合评分（不使用CH指数）
        fair_score = (
            0.30 * norm_sil +      # 轮廓系数
            0.25 * norm_db +       # DB指数
            0.20 * norm_comp +     # 紧密度
            0.15 * norm_sep +      # 分离度
            0.10 * norm_balance    # 平衡性
        ) * noise_penalty
        
        result['fair_comprehensive_score'] = fair_score
        
        logging.info(f"{result['algorithm']} (k={result.get('n_clusters', 'auto')}): "
                    f"公平评分={fair_score:.4f}")
    
    return results

def calculate_biased_comprehensive_score(results):
    """
    计算传统的（可能有偏向的）综合评分
    """
    logging.info("计算传统的综合评分...")
    
    # 提取所有指标（包括CH指数）
    all_silhouette = []
    all_ch = []
    all_db = []
    all_balance = []
    
    for result in results:
        if 'silhouette' in result and result['silhouette'] > -1:
            all_silhouette.append(result['silhouette'])
        if 'ch_score' in result:
            all_ch.append(result['ch_score'])
        if 'db_score' in result and result['db_score'] != float('inf'):
            all_db.append(result['db_score'])
        if 'balance_score' in result:
            all_balance.append(result['balance_score'])
    
    # 计算归一化参数
    sil_min, sil_max = min(all_silhouette) if all_silhouette else (0, 1), max(all_silhouette) if all_silhouette else (0, 1)
    ch_min, ch_max = min(all_ch) if all_ch else (0, 1), max(all_ch) if all_ch else (0, 1)
    db_min, db_max = min(all_db) if all_db else (0, 1), max(all_db) if all_db else (0, 1)
    
    # 为每个结果计算传统评分
    for result in results:
        # 归一化指标
        if sil_max > sil_min and 'silhouette' in result:
            norm_sil = (result['silhouette'] - sil_min) / (sil_max - sil_min)
        else:
            norm_sil = 0.5
        
        if ch_max > ch_min and 'ch_score' in result:
            norm_ch = (result['ch_score'] - ch_min) / (ch_max - ch_min)
        else:
            norm_ch = 0.5
        
        if db_max > db_min and 'db_score' in result and result['db_score'] != float('inf'):
            norm_db = 1 - (result['db_score'] - db_min) / (db_max - db_min)
        else:
            norm_db = 0.5
        
        if 'balance_score' in result:
            norm_balance = 1 / (1 + result['balance_score'])
        else:
            norm_balance = 0.5
        
        # 传统综合评分（使用CH指数）
        traditional_score = (
            0.25 * norm_sil +      # 轮廓系数
            0.35 * norm_ch +       # CH指数（高权重）
            0.25 * norm_db +       # DB指数
            0.15 * norm_balance    # 平衡性
        )
        
        result['traditional_comprehensive_score'] = traditional_score
        
        logging.info(f"{result['algorithm']} (k={result.get('n_clusters', 'auto')}): "
                    f"传统评分={traditional_score:.4f}")
    
    return results

# ==================== 主函数 ====================

def main():
    """
    主函数：执行算法偏向性分析
    """
    # 设置日志
    log_file = setup_logging()
    logging.info("开始算法偏向性分析...")
    
    # 加载数据
    df = load_and_prepare_data()
    if df is None:
        return
    
    # 提取特征
    feature_df = extract_features_for_bias_analysis(df)
    if feature_df is None:
        return
    
    # 数据标准化
    scaler = StandardScaler()
    X = scaler.fit_transform(feature_df)
    
    logging.info(f"数据准备完成，特征维度: {X.shape}")
    
    # 执行不同算法的聚类
    all_results = []
    
    # K-means聚类
    n_clusters_range = [3, 4, 5, 6]
    kmeans_results = perform_kmeans_clustering(X, n_clusters_range)
    all_results.extend(kmeans_results)
    
    # 层次聚类
    hierarchical_results = perform_hierarchical_clustering(X, n_clusters_range)
    all_results.extend(hierarchical_results)
    
    # 高斯混合模型
    gmm_results = perform_gaussian_mixture_clustering(X, n_clusters_range)
    all_results.extend(gmm_results)
    
    # DBSCAN算法已移除
    
    # 计算两种评分方法
    all_results = calculate_fair_comprehensive_score(all_results)
    all_results = calculate_biased_comprehensive_score(all_results)
    
    # 分析偏向性
    analyze_algorithm_bias(all_results)
    
    # 创建可视化
    create_bias_analysis_visualization(all_results, CHART_DIR)
    
    # 生成报告
    generate_bias_analysis_report(all_results, OUTPUT_DIR)
    
    logging.info(f"算法偏向性分析完成，结果保存到: {OUTPUT_DIR}")
    logging.info(f"日志文件: {log_file}")

def analyze_algorithm_bias(results):
    """
    分析算法偏向性
    """
    logging.info("\n=== 算法偏向性分析 ===")
    
    # 按算法分组
    algorithms = {}
    for result in results:
        alg = result['algorithm']
        if alg not in algorithms:
            algorithms[alg] = []
        algorithms[alg].append(result)
    
    # 分析传统评分方法的偏向
    logging.info("\n传统评分方法结果:")
    traditional_best = {}
    for alg, alg_results in algorithms.items():
        best_result = max(alg_results, key=lambda x: x['traditional_comprehensive_score'])
        traditional_best[alg] = best_result
        logging.info(f"{alg}: 最佳评分={best_result['traditional_comprehensive_score']:.4f}, "
                    f"聚类数={best_result.get('n_clusters', 'auto')}")
    
    # 分析公平评分方法的结果
    logging.info("\n公平评分方法结果:")
    fair_best = {}
    for alg, alg_results in algorithms.items():
        best_result = max(alg_results, key=lambda x: x['fair_comprehensive_score'])
        fair_best[alg] = best_result
        logging.info(f"{alg}: 最佳评分={best_result['fair_comprehensive_score']:.4f}, "
                    f"聚类数={best_result.get('n_clusters', 'auto')}")
    
    # 比较两种方法的差异
    logging.info("\n偏向性分析结果:")
    
    traditional_winner = max(traditional_best.items(), key=lambda x: x[1]['traditional_comprehensive_score'])
    fair_winner = max(fair_best.items(), key=lambda x: x[1]['fair_comprehensive_score'])
    
    logging.info(f"传统方法最优算法: {traditional_winner[0]} (评分: {traditional_winner[1]['traditional_comprehensive_score']:.4f})")
    logging.info(f"公平方法最优算法: {fair_winner[0]} (评分: {fair_winner[1]['fair_comprehensive_score']:.4f})")
    
    if traditional_winner[0] == 'K-means' and fair_winner[0] != 'K-means':
        logging.warning("⚠️ 检测到系统性偏向：传统方法偏向K-means算法！")
    elif traditional_winner[0] != fair_winner[0]:
        logging.info("✓ 两种方法选择了不同的最优算法，说明传统方法可能存在偏向")
    else:
        logging.info("✓ 两种方法选择了相同的最优算法")

def create_bias_analysis_visualization(results, output_dir):
    """
    创建偏向性分析可视化
    """
    logging.info("创建偏向性分析可视化...")
    
    # 转换为DataFrame
    df_results = pd.DataFrame(results)
    
    # 1. 算法评分对比
    fig, axes = plt.subplots(2, 2, figsize=(16, 12))
    fig.suptitle('聚类算法偏向性分析', fontsize=16, fontweight='bold')
    
    # 传统评分对比
    ax1 = axes[0, 0]
    algorithms = df_results['algorithm'].unique()
    colors = plt.cm.Set3(np.linspace(0, 1, len(algorithms)))
    
    for i, alg in enumerate(algorithms):
        alg_data = df_results[df_results['algorithm'] == alg]
        if 'n_clusters' in alg_data.columns:
            ax1.plot(alg_data['n_clusters'], alg_data['traditional_comprehensive_score'], 
                    'o-', linewidth=2, markersize=6, label=alg, color=colors[i])
    
    ax1.set_title('传统评分方法（可能有偏向）', fontweight='bold')
    ax1.set_xlabel('聚类数')
    ax1.set_ylabel('综合评分')
    ax1.legend()
    ax1.grid(True, alpha=0.3)
    
    # 公平评分对比
    ax2 = axes[0, 1]
    for i, alg in enumerate(algorithms):
        alg_data = df_results[df_results['algorithm'] == alg]
        if 'n_clusters' in alg_data.columns:
            ax2.plot(alg_data['n_clusters'], alg_data['fair_comprehensive_score'], 
                    'o-', linewidth=2, markersize=6, label=alg, color=colors[i])
    
    ax2.set_title('公平评分方法（减少偏向）', fontweight='bold')
    ax2.set_xlabel('聚类数')
    ax2.set_ylabel('综合评分')
    ax2.legend()
    ax2.grid(True, alpha=0.3)
    
    # CH指数对比（显示偏向性）
    ax3 = axes[1, 0]
    for i, alg in enumerate(algorithms):
        alg_data = df_results[df_results['algorithm'] == alg]
        if 'ch_score' in alg_data.columns and 'n_clusters' in alg_data.columns:
            ax3.plot(alg_data['n_clusters'], alg_data['ch_score'], 
                    'o-', linewidth=2, markersize=6, label=alg, color=colors[i])
    
    ax3.set_title('CH指数对比（K-means优势明显）', fontweight='bold')
    ax3.set_xlabel('聚类数')
    ax3.set_ylabel('CH指数')
    ax3.legend()
    ax3.grid(True, alpha=0.3)
    
    # 轮廓系数对比（相对公平）
    ax4 = axes[1, 1]
    for i, alg in enumerate(algorithms):
        alg_data = df_results[df_results['algorithm'] == alg]
        if 'silhouette' in alg_data.columns and 'n_clusters' in alg_data.columns:
            ax4.plot(alg_data['n_clusters'], alg_data['silhouette'], 
                    'o-', linewidth=2, markersize=6, label=alg, color=colors[i])
    
    ax4.set_title('轮廓系数对比（相对公平）', fontweight='bold')
    ax4.set_xlabel('聚类数')
    ax4.set_ylabel('轮廓系数')
    ax4.legend()
    ax4.grid(True, alpha=0.3)
    
    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, '算法偏向性分析.png'), dpi=300, bbox_inches='tight')
    plt.close()
    
    logging.info(f"偏向性分析图表已保存到: {output_dir}")

def generate_bias_analysis_report(results, output_dir):
    """
    生成偏向性分析报告
    """
    logging.info("生成偏向性分析报告...")
    
    report_path = os.path.join(output_dir, '算法偏向性分析报告.txt')
    
    with open(report_path, 'w', encoding='utf-8') as f:
        f.write("聚类算法偏向性分析报告\n")
        f.write("=" * 50 + "\n\n")
        
        f.write("1. 分析目的\n")
        f.write("-" * 20 + "\n")
        f.write("验证现有评分方法是否对K-means算法存在系统性偏向\n")
        f.write("设计更公平的评估体系，减少算法偏向性\n\n")
        
        f.write("2. 发现的问题\n")
        f.write("-" * 20 + "\n")
        f.write("1. CH指数对K-means有天然优势（优化目标一致）\n")
        f.write("2. 传统评分方法权重分配不合理\n")
        f.write("3. 缺乏算法无关的评价指标\n")
        f.write("4. 评价指标选择存在偏向性\n\n")
        
        f.write("3. 修复策略\n")
        f.write("-" * 20 + "\n")
        f.write("1. 移除或降低CH指数权重\n")
        f.write("2. 增加算法无关的评价指标（紧密度、分离度）\n")
        f.write("3. 使用相对排名归一化方法\n")
        f.write("4. 考虑算法特性的差异化评估\n\n")
        
        f.write("4. 评估结果对比\n")
        f.write("-" * 20 + "\n")
        
        # 按算法分组分析
        algorithms = {}
        for result in results:
            alg = result['algorithm']
            if alg not in algorithms:
                algorithms[alg] = []
            algorithms[alg].append(result)
        
        f.write("传统评分方法（可能有偏向）:\n")
        traditional_best = {}
        for alg, alg_results in algorithms.items():
            best_result = max(alg_results, key=lambda x: x['traditional_comprehensive_score'])
            traditional_best[alg] = best_result
            f.write(f"  {alg}: 最佳评分={best_result['traditional_comprehensive_score']:.4f}, "
                   f"聚类数={best_result.get('n_clusters', 'auto')}\n")
        
        f.write("\n公平评分方法（减少偏向）:\n")
        fair_best = {}
        for alg, alg_results in algorithms.items():
            best_result = max(alg_results, key=lambda x: x['fair_comprehensive_score'])
            fair_best[alg] = best_result
            f.write(f"  {alg}: 最佳评分={best_result['fair_comprehensive_score']:.4f}, "
                   f"聚类数={best_result.get('n_clusters', 'auto')}\n")
        
        f.write("\n5. 偏向性检测结果\n")
        f.write("-" * 20 + "\n")
        
        traditional_winner = max(traditional_best.items(), key=lambda x: x[1]['traditional_comprehensive_score'])
        fair_winner = max(fair_best.items(), key=lambda x: x[1]['fair_comprehensive_score'])
        
        f.write(f"传统方法最优算法: {traditional_winner[0]}\n")
        f.write(f"公平方法最优算法: {fair_winner[0]}\n")
        
        if traditional_winner[0] == 'K-means' and fair_winner[0] != 'K-means':
            f.write("\n⚠️ 检测结果: 传统方法确实存在对K-means的系统性偏向！\n")
            f.write("建议使用公平评分方法进行算法选择。\n")
        elif traditional_winner[0] != fair_winner[0]:
            f.write("\n✓ 检测结果: 两种方法选择了不同的最优算法\n")
            f.write("说明传统方法可能存在偏向，建议进一步验证。\n")
        else:
            f.write("\n✓ 检测结果: 两种方法选择了相同的最优算法\n")
            f.write("在当前数据集上，偏向性问题不明显。\n")
        
        f.write("\n6. 建议\n")
        f.write("-" * 20 + "\n")
        f.write("1. 使用公平评分方法进行算法选择\n")
        f.write("2. 减少对CH指数的依赖\n")
        f.write("3. 增加算法无关的评价指标\n")
        f.write("4. 考虑数据特性选择合适的算法\n")
        f.write("5. 进行多次验证确保结果稳定性\n")
    
    logging.info(f"偏向性分析报告已保存到: {report_path}")

if __name__ == "__main__":
    main()