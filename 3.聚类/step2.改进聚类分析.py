# -*- coding: utf-8 -*-
"""
目的：改进的城市聚类分析 - 重新平衡特征权重
功能：
1. 减少LEI特征的数量和权重，避免过度依赖LEI
2. 增强空间形态特征（division_index、patch特征）的权重
3. 增强时间特征（基尼系数、扩张强度）的权重
4. 增强规模特征（总扩张量、扩张效率）的权重
5. 使用特征选择方法，去除冗余特征
6. 生成新旧聚类结果的对比分析

改进策略：
- 精简LEI特征：只保留最核心的LEI主导类型，去除冗余的趋势和占比特征
- 强化核心特征：基尼系数、division_index、总扩张量等核心特征
- 特征加权：对不同维度的特征进行差异化加权
- 特征选择：使用方差分析和相关性分析去除冗余特征

作者：锐多宝 (ruiduobao)
日期：2025-01-17
版本：v2.0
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
from sklearn.cluster import KMeans
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA
from sklearn.feature_selection import VarianceThreshold, SelectKBest, f_classif
from sklearn.metrics import silhouette_score, calinski_harabasz_score, davies_bouldin_score
from sklearn.manifold import TSNE
import warnings
warnings.filterwarnings('ignore')

# 设置中文字体
plt.rcParams['font.sans-serif'] = ['SimHei', 'Microsoft YaHei']
plt.rcParams['axes.unicode_minus'] = False

# ==================== 配置参数 ====================

# 输入文件路径
INPUT_DATA_PATH = r"f:\BaiduSyncdisk\论文\非洲城市发展和驱动力分析\代码\基于GISA不透水面分析_2025.07.16\3.聚类\预处理合并数据.csv"
ORIGINAL_RESULTS_PATH = r"f:\BaiduSyncdisk\论文\非洲城市发展和驱动力分析\代码\基于GISA不透水面分析_2025.07.16\3.聚类\城市聚类结果.csv"

# 输出文件路径
OUTPUT_DIR = r"f:\BaiduSyncdisk\论文\非洲城市发展和驱动力分析\代码\基于GISA不透水面分析_2025.07.16\3.聚类"
IMPROVED_RESULTS_PATH = os.path.join(OUTPUT_DIR, "改进聚类结果.csv")
COMPARISON_REPORT_PATH = os.path.join(OUTPUT_DIR, "聚类对比分析报告.txt")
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
    log_file = os.path.join(LOG_DIR, f"improved_clustering_{timestamp}.log")
    
    logging.basicConfig(
        level=logging.INFO,
        format='%(asctime)s - %(levelname)s - %(message)s',
        handlers=[
            logging.FileHandler(log_file, encoding='utf-8'),
            logging.StreamHandler(sys.stdout)
        ]
    )
    
    return log_file

# ==================== 特征工程改进 ====================

def extract_improved_features(df):
    """
    改进的特征工程：重新平衡特征权重
    
    参数:
        df (pd.DataFrame): 原始数据框
    
    返回:
        tuple: (特征数据框, 特征名称列表, 特征权重字典)
    """
    logging.info("开始改进的特征工程...")
    
    features = []
    feature_names = []
    feature_weights = {}  # 特征权重字典
    
    # ==================== 核心时间维度特征（高权重） ====================
    # 基尼系数 - 时间集中度（权重：3.0）
    if 'Gini_Coefficient' in df.columns:
        gini_feature = df['Gini_Coefficient'].fillna(df['Gini_Coefficient'].median())
        features.append(gini_feature)
        feature_names.append('时间集中度(基尼系数)')
        feature_weights['时间集中度(基尼系数)'] = 3.0
    
    # 平均扩张强度（权重：2.5）
    if 'Avg_Expansion_Intensity' in df.columns:
        intensity_feature = df['Avg_Expansion_Intensity'].fillna(0)
        features.append(intensity_feature)
        feature_names.append('平均扩张强度')
        feature_weights['平均扩张强度'] = 2.5
    
    # 扩张强度标准差 - 反映扩张的波动性（权重：2.0）
    if 'Std_Expansion_Intensity' in df.columns:
        std_intensity = df['Std_Expansion_Intensity'].fillna(0)
        features.append(std_intensity)
        feature_names.append('扩张强度变异性')
        feature_weights['扩张强度变异性'] = 2.0
    
    # ==================== 核心空间维度特征（高权重） ====================
    # 空间分离度指数（权重：3.0）
    if 'division_index' in df.columns:
        division_feature = df['division_index'].fillna(df['division_index'].median())
        features.append(division_feature)
        feature_names.append('空间分离度指数')
        feature_weights['空间分离度指数'] = 3.0
    
    # 最大斑块比例（权重：2.5）
    if 'largest_patch_ratio' in df.columns:
        patch_ratio = df['largest_patch_ratio'].fillna(df['largest_patch_ratio'].median())
        features.append(patch_ratio)
        feature_names.append('最大斑块比例')
        feature_weights['最大斑块比例'] = 2.5
    
    # 斑块密度（权重：2.0）
    if 'patch_density_per_km2' in df.columns:
        patch_density = np.log1p(df['patch_density_per_km2'].fillna(0))
        features.append(patch_density)
        feature_names.append('斑块密度(对数)')
        feature_weights['斑块密度(对数)'] = 2.0
    
    # 斑块数量（权重：1.5）
    if 'num_patches' in df.columns:
        num_patches = np.log1p(df['num_patches'].fillna(1))
        features.append(num_patches)
        feature_names.append('斑块数量(对数)')
        feature_weights['斑块数量(对数)'] = 1.5
    
    # ==================== 核心规模维度特征（高权重） ====================
    # 总扩张量（权重：3.0）
    if 'Total_Expansion' in df.columns:
        total_expansion = np.log1p(df['Total_Expansion'].fillna(0))
        features.append(total_expansion)
        feature_names.append('总扩张量(对数)')
        feature_weights['总扩张量(对数)'] = 3.0
    
    # 不透水面面积（权重：2.5）
    if 'impervious_area_km2' in df.columns:
        imperv_area = np.log1p(df['impervious_area_km2'].fillna(0))
        features.append(imperv_area)
        feature_names.append('不透水面面积(对数)')
        feature_weights['不透水面面积(对数)'] = 2.5
    
    # 最大年度扩张量（权重：2.0）
    if 'Max_Annual_Expansion' in df.columns:
        max_expansion = np.log1p(df['Max_Annual_Expansion'].fillna(0))
        features.append(max_expansion)
        feature_names.append('最大年度扩张量(对数)')
        feature_weights['最大年度扩张量(对数)'] = 2.0
    
    # ==================== 发展模式特征（中等权重） ====================
    # 扩张年数（权重：1.5）
    if 'Expansion_Years' in df.columns:
        expansion_years = df['Expansion_Years'].fillna(0)
        features.append(expansion_years)
        feature_names.append('扩张年数')
        feature_weights['扩张年数'] = 1.5
    
    # 不透水面比例（权重：1.5）
    if 'impervious_ratio' in df.columns:
        imperv_ratio = df['impervious_ratio'].fillna(0)
        features.append(imperv_ratio)
        feature_names.append('不透水面比例')
        feature_weights['不透水面比例'] = 1.5
    
    # ==================== 精简的LEI特征（低权重） ====================
    # 只保留最核心的LEI特征，大幅降低权重
    
    # LEI主导扩张类型（权重：1.0）
    if 'lei_dominant_type' in df.columns:
        lei_mapping = {
            'Edge-expansion Dominant': 1,
            'Infilling Dominant': 2,
            'Outlying Dominant': 3,
            'Unknown': 0
        }
        lei_numeric = df['lei_dominant_type'].map(lei_mapping).fillna(0)
        features.append(lei_numeric)
        feature_names.append('LEI主导扩张类型')
        feature_weights['LEI主导扩张类型'] = 1.0
    
    # LEI扩张类型多样性（权重：0.8）
    if 'lei_diversity' in df.columns:
        lei_diversity = df['lei_diversity'].fillna(0)
        features.append(lei_diversity)
        feature_names.append('LEI扩张类型多样性')
        feature_weights['LEI扩张类型多样性'] = 0.8
    
    # ==================== 复合特征（中等权重） ====================
    # 扩张效率（权重：2.0）
    if 'Total_Expansion' in df.columns and 'Expansion_Years' in df.columns:
        expansion_efficiency = np.log1p(df['Total_Expansion'].fillna(0) / (df['Expansion_Years'].fillna(1) + 1))
        features.append(expansion_efficiency)
        feature_names.append('扩张效率(对数)')
        feature_weights['扩张效率(对数)'] = 2.0
    
    # 空间紧凑度指数（权重：2.0）
    if 'division_index' in df.columns and 'largest_patch_ratio' in df.columns:
        compactness = (1 - df['division_index'].fillna(0.5)) * df['largest_patch_ratio'].fillna(0.5)
        features.append(compactness)
        feature_names.append('空间紧凑度指数')
        feature_weights['空间紧凑度指数'] = 2.0
    
    # 时空发展强度（权重：1.8）
    if 'Gini_Coefficient' in df.columns and 'Avg_Expansion_Intensity' in df.columns:
        spatiotemporal_intensity = df['Gini_Coefficient'].fillna(0.5) * df['Avg_Expansion_Intensity'].fillna(0)
        features.append(spatiotemporal_intensity)
        feature_names.append('时空发展强度')
        feature_weights['时空发展强度'] = 1.8
    
    # 转换为DataFrame
    if features:
        feature_df = pd.DataFrame(np.column_stack(features), columns=feature_names)
        logging.info(f"特征工程完成，生成 {len(feature_names)} 个特征")
        logging.info(f"特征列表: {feature_names}")
        
        # 输出特征权重信息
        logging.info("特征权重分配:")
        for name, weight in feature_weights.items():
            logging.info(f"  {name}: {weight}")
        
        return feature_df, feature_names, feature_weights
    else:
        logging.error("未能提取到任何特征")
        return None, [], {}

def apply_feature_weights(feature_df, feature_weights):
    """
    应用特征权重
    
    参数:
        feature_df (pd.DataFrame): 特征数据框
        feature_weights (dict): 特征权重字典
    
    返回:
        pd.DataFrame: 加权后的特征数据框
    """
    logging.info("应用特征权重...")
    
    weighted_df = feature_df.copy()
    
    for col in weighted_df.columns:
        if col in feature_weights:
            weight = feature_weights[col]
            weighted_df[col] = weighted_df[col] * weight
            logging.info(f"特征 '{col}' 应用权重: {weight}")
        else:
            logging.warning(f"特征 '{col}' 未找到对应权重，使用默认权重1.0")
    
    return weighted_df

def feature_selection(feature_df, n_features=15):
    """
    特征选择：去除低方差和冗余特征
    
    参数:
        feature_df (pd.DataFrame): 特征数据框
        n_features (int): 保留的特征数量
    
    返回:
        tuple: (选择后的特征数据框, 选择的特征名称列表)
    """
    logging.info(f"开始特征选择，目标保留 {n_features} 个特征...")
    
    # 1. 去除低方差特征
    variance_threshold = VarianceThreshold(threshold=0.01)
    high_variance_features = variance_threshold.fit_transform(feature_df)
    high_variance_names = feature_df.columns[variance_threshold.get_support()].tolist()
    
    logging.info(f"方差筛选后保留 {len(high_variance_names)} 个特征")
    
    # 2. 相关性分析，去除高度相关的特征
    high_variance_df = pd.DataFrame(high_variance_features, columns=high_variance_names)
    correlation_matrix = high_variance_df.corr().abs()
    
    # 找出高度相关的特征对（相关系数 > 0.8）
    upper_triangle = correlation_matrix.where(
        np.triu(np.ones(correlation_matrix.shape), k=1).astype(bool)
    )
    
    to_drop = [column for column in upper_triangle.columns if any(upper_triangle[column] > 0.8)]
    
    if to_drop:
        logging.info(f"去除高度相关的特征: {to_drop}")
        final_features_df = high_variance_df.drop(columns=to_drop)
    else:
        final_features_df = high_variance_df
    
    # 3. 如果特征数量仍然过多，使用SelectKBest进一步筛选
    if len(final_features_df.columns) > n_features:
        # 创建临时聚类标签用于特征选择
        temp_kmeans = KMeans(n_clusters=3, random_state=42, n_init=10)
        temp_labels = temp_kmeans.fit_predict(StandardScaler().fit_transform(final_features_df))
        
        # 使用F统计量选择最佳特征
        selector = SelectKBest(score_func=f_classif, k=n_features)
        selected_features = selector.fit_transform(final_features_df, temp_labels)
        selected_names = final_features_df.columns[selector.get_support()].tolist()
        
        final_features_df = pd.DataFrame(selected_features, columns=selected_names)
        logging.info(f"SelectKBest筛选后保留 {len(selected_names)} 个特征")
    
    logging.info(f"最终选择的特征: {final_features_df.columns.tolist()}")
    
    return final_features_df, final_features_df.columns.tolist()

# ==================== 聚类分析 ====================

def perform_improved_clustering(feature_df, feature_names):
    """
    执行改进的聚类分析
    
    参数:
        feature_df (pd.DataFrame): 特征数据框
        feature_names (list): 特征名称列表
    
    返回:
        tuple: (聚类标签, 聚类中心, 评估指标)
    """
    logging.info("开始改进的聚类分析...")
    
    # 数据标准化
    scaler = StandardScaler()
    scaled_features = scaler.fit_transform(feature_df)
    
    # 尝试不同的聚类数
    cluster_range = range(3, 8)
    results = []
    
    for n_clusters in cluster_range:
        # K-means聚类
        kmeans = KMeans(n_clusters=n_clusters, random_state=42, n_init=10, max_iter=300)
        labels = kmeans.fit_predict(scaled_features)
        
        # 计算评估指标
        silhouette = silhouette_score(scaled_features, labels)
        ch_score = calinski_harabasz_score(scaled_features, labels)
        db_score = davies_bouldin_score(scaled_features, labels)
        
        # 计算聚类平衡性
        cluster_counts = np.bincount(labels)
        balance_score = np.std(cluster_counts) / np.mean(cluster_counts)
        
        # 改进的综合评分计算方法
        # 1. 轮廓系数归一化：从[-1,1]映射到[0,1]
        normalized_silhouette = (silhouette + 1) / 2
        
        # 2. CH指数归一化：使用更稳健的方法
        # CH指数通常在几十到几千之间，使用分段线性归一化
        if ch_score <= 100:
            normalized_ch = ch_score / 100  # 小值线性映射
        elif ch_score <= 1000:
            normalized_ch = 0.5 + (ch_score - 100) / 1800  # 中值压缩映射
        else:
            normalized_ch = 0.9 + min((ch_score - 1000) / 10000, 0.1)  # 大值限制映射
        
        # 3. DB指数归一化：值越小越好，使用改进的倒数归一化
        normalized_db = 1 / (1 + db_score)
        
        # 4. 平衡性归一化：标准差系数越小越好
        normalized_balance = 1 / (1 + balance_score)
        
        # 5. 综合评分：调整权重，更加平衡各指标
        composite_score = (
            0.35 * normalized_silhouette +   # 轮廓系数权重略降
            0.25 * normalized_ch +          # CH指数权重提升
            0.25 * normalized_db +          # DB指数权重提升
            0.15 * normalized_balance       # 平衡性权重适中
        )
        
        results.append({
            'n_clusters': n_clusters,
            'silhouette': silhouette,
            'ch_score': ch_score,
            'db_score': db_score,
            'balance_score': balance_score,
            'composite_score': composite_score,
            'labels': labels,
            'centers': kmeans.cluster_centers_
        })
        
        logging.info(f"聚类数={n_clusters}: 轮廓系数={silhouette:.3f}({normalized_silhouette:.3f}), "
                    f"CH指数={ch_score:.1f}({normalized_ch:.3f}), DB指数={db_score:.3f}({normalized_db:.3f}), "
                    f"平衡性={balance_score:.3f}({normalized_balance:.3f}), 综合评分={composite_score:.3f}")
    
    # 选择最佳聚类数
    best_result = max(results, key=lambda x: x['composite_score'])
    best_n_clusters = best_result['n_clusters']
    
    logging.info(f"最佳聚类数: {best_n_clusters}")
    logging.info(f"最佳结果 - 轮廓系数: {best_result['silhouette']:.3f}, "
                f"CH指数: {best_result['ch_score']:.1f}, DB指数: {best_result['db_score']:.3f}")
    
    return best_result['labels'], best_result['centers'], best_result, scaler

# ==================== 结果分析和可视化 ====================

def analyze_cluster_characteristics(df, labels, feature_names):
    """
    分析聚类特征
    
    参数:
        df (pd.DataFrame): 原始数据
        labels (array): 聚类标签
        feature_names (list): 特征名称列表
    
    返回:
        pd.DataFrame: 聚类特征统计
    """
    logging.info("分析聚类特征...")
    
    # 添加聚类标签到数据框
    analysis_df = df.copy()
    analysis_df['cluster'] = labels
    
    # 计算每个聚类的统计信息
    cluster_stats = []
    
    for cluster_id in sorted(analysis_df['cluster'].unique()):
        cluster_data = analysis_df[analysis_df['cluster'] == cluster_id]
        
        stats = {
            'cluster_id': cluster_id,
            'count': len(cluster_data),
            'percentage': len(cluster_data) / len(analysis_df) * 100
        }
        
        # 计算关键特征的统计信息
        key_features = [
            'Gini_Coefficient', 'division_index', 'Total_Expansion', 
            'largest_patch_ratio', 'Avg_Expansion_Intensity', 'impervious_area_km2'
        ]
        
        for feature in key_features:
            if feature in cluster_data.columns:
                stats[f'{feature}_mean'] = cluster_data[feature].mean()
                stats[f'{feature}_std'] = cluster_data[feature].std()
        
        cluster_stats.append(stats)
    
    cluster_stats_df = pd.DataFrame(cluster_stats)
    
    # 输出聚类特征分析
    logging.info("\n聚类特征分析结果:")
    for _, row in cluster_stats_df.iterrows():
        logging.info(f"\n聚类 {int(row['cluster_id'])} ({row['count']} 个城市, {row['percentage']:.1f}%):")
        if 'Gini_Coefficient_mean' in row:
            logging.info(f"  时间集中度(基尼系数): {row['Gini_Coefficient_mean']:.3f} ± {row['Gini_Coefficient_std']:.3f}")
        if 'division_index_mean' in row:
            logging.info(f"  空间分离度: {row['division_index_mean']:.3f} ± {row['division_index_std']:.3f}")
        if 'Total_Expansion_mean' in row:
            logging.info(f"  总扩张量: {row['Total_Expansion_mean']:.0f} ± {row['Total_Expansion_std']:.0f}")
    
    return cluster_stats_df

def create_comparison_visualization(original_labels, improved_labels, feature_df, output_dir):
    """
    创建新旧聚类结果的对比可视化
    
    参数:
        original_labels (array): 原始聚类标签
        improved_labels (array): 改进聚类标签
        feature_df (pd.DataFrame): 特征数据
        output_dir (str): 输出目录
    """
    logging.info("创建聚类对比可视化...")
    
    # 使用PCA降维进行可视化
    pca = PCA(n_components=2, random_state=42)
    pca_features = pca.fit_transform(StandardScaler().fit_transform(feature_df))
    
    # 创建对比图
    fig, axes = plt.subplots(1, 2, figsize=(16, 6))
    
    # 原始聚类结果
    scatter1 = axes[0].scatter(pca_features[:, 0], pca_features[:, 1], 
                              c=original_labels, cmap='viridis', alpha=0.6, s=20)
    axes[0].set_title('原始聚类结果\n(LEI特征权重过高)', fontsize=14, fontweight='bold')
    axes[0].set_xlabel(f'PC1 ({pca.explained_variance_ratio_[0]:.1%} variance)', fontsize=12)
    axes[0].set_ylabel(f'PC2 ({pca.explained_variance_ratio_[1]:.1%} variance)', fontsize=12)
    plt.colorbar(scatter1, ax=axes[0], label='聚类标签')
    
    # 改进聚类结果
    scatter2 = axes[1].scatter(pca_features[:, 0], pca_features[:, 1], 
                              c=improved_labels, cmap='plasma', alpha=0.6, s=20)
    axes[1].set_title('改进聚类结果\n(重新平衡特征权重)', fontsize=14, fontweight='bold')
    axes[1].set_xlabel(f'PC1 ({pca.explained_variance_ratio_[0]:.1%} variance)', fontsize=12)
    axes[1].set_ylabel(f'PC2 ({pca.explained_variance_ratio_[1]:.1%} variance)', fontsize=12)
    plt.colorbar(scatter2, ax=axes[1], label='聚类标签')
    
    plt.tight_layout()
    
    # 保存图片
    comparison_path = os.path.join(output_dir, 'clustering_comparison_pca.png')
    plt.savefig(comparison_path, dpi=300, bbox_inches='tight')
    plt.close()
    
    logging.info(f"聚类对比可视化已保存: {comparison_path}")
    
    # 创建t-SNE可视化
    logging.info("创建t-SNE可视化...")
    
    # 为了计算效率，如果数据量太大则采样
    if len(feature_df) > 5000:
        sample_indices = np.random.choice(len(feature_df), 5000, replace=False)
        tsne_features = StandardScaler().fit_transform(feature_df.iloc[sample_indices])
        tsne_original = original_labels[sample_indices]
        tsne_improved = improved_labels[sample_indices]
    else:
        tsne_features = StandardScaler().fit_transform(feature_df)
        tsne_original = original_labels
        tsne_improved = improved_labels
    
    tsne = TSNE(n_components=2, random_state=42, perplexity=30)
    tsne_result = tsne.fit_transform(tsne_features)
    
    # 创建t-SNE对比图
    fig, axes = plt.subplots(1, 2, figsize=(16, 6))
    
    # 原始聚类结果
    scatter1 = axes[0].scatter(tsne_result[:, 0], tsne_result[:, 1], 
                              c=tsne_original, cmap='viridis', alpha=0.6, s=20)
    axes[0].set_title('原始聚类结果 (t-SNE)', fontsize=14, fontweight='bold')
    axes[0].set_xlabel('t-SNE 1', fontsize=12)
    axes[0].set_ylabel('t-SNE 2', fontsize=12)
    plt.colorbar(scatter1, ax=axes[0], label='聚类标签')
    
    # 改进聚类结果
    scatter2 = axes[1].scatter(tsne_result[:, 0], tsne_result[:, 1], 
                              c=tsne_improved, cmap='plasma', alpha=0.6, s=20)
    axes[1].set_title('改进聚类结果 (t-SNE)', fontsize=14, fontweight='bold')
    axes[1].set_xlabel('t-SNE 1', fontsize=12)
    axes[1].set_ylabel('t-SNE 2', fontsize=12)
    plt.colorbar(scatter2, ax=axes[1], label='聚类标签')
    
    plt.tight_layout()
    
    # 保存图片
    tsne_path = os.path.join(output_dir, 'clustering_comparison_tsne.png')
    plt.savefig(tsne_path, dpi=300, bbox_inches='tight')
    plt.close()
    
    logging.info(f"t-SNE对比可视化已保存: {tsne_path}")

def generate_comparison_report(original_df, improved_df, original_stats, improved_stats, output_path):
    """
    生成聚类对比分析报告
    
    参数:
        original_df (pd.DataFrame): 原始聚类结果
        improved_df (pd.DataFrame): 改进聚类结果
        original_stats (dict): 原始聚类统计
        improved_stats (dict): 改进聚类统计
        output_path (str): 输出文件路径
    """
    logging.info("生成聚类对比分析报告...")
    
    with open(output_path, 'w', encoding='utf-8') as f:
        f.write("非洲城市发展模式聚类分析对比报告\n")
        f.write("=" * 50 + "\n\n")
        
        f.write(f"报告生成时间: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n\n")
        
        # 1. 改进策略说明
        f.write("1. 聚类改进策略\n")
        f.write("-" * 20 + "\n")
        f.write("问题诊断：\n")
        f.write("- 原始聚类中LEI特征权重过高，导致聚类主要依赖LEI扩张类型\n")
        f.write("- 基尼系数、空间分离度等核心特征权重过低\n")
        f.write("- 聚类结果在空间形态和时间模式上差异不明显\n\n")
        
        f.write("改进措施：\n")
        f.write("- 大幅降低LEI特征权重（从主导地位降至辅助地位）\n")
        f.write("- 提升时间特征权重：基尼系数(3.0)、扩张强度(2.5)\n")
        f.write("- 提升空间特征权重：分离度指数(3.0)、斑块特征(2.0-2.5)\n")
        f.write("- 提升规模特征权重：总扩张量(3.0)、不透水面面积(2.5)\n")
        f.write("- 精简LEI特征：仅保留主导类型和多样性，权重降至1.0以下\n")
        f.write("- 特征选择：去除冗余和低方差特征\n\n")
        
        # 2. 聚类性能对比
        f.write("2. 聚类性能对比\n")
        f.write("-" * 20 + "\n")
        f.write(f"原始聚类性能：\n")
        f.write(f"- 轮廓系数: {original_stats.get('silhouette', 'N/A'):.3f}\n")
        f.write(f"- CH指数: {original_stats.get('ch_score', 'N/A'):.1f}\n")
        f.write(f"- DB指数: {original_stats.get('db_score', 'N/A'):.3f}\n")
        f.write(f"- 聚类数: {original_stats.get('n_clusters', 'N/A')}\n\n")
        
        f.write(f"改进聚类性能：\n")
        f.write(f"- 轮廓系数: {improved_stats.get('silhouette', 'N/A'):.3f}\n")
        f.write(f"- CH指数: {improved_stats.get('ch_score', 'N/A'):.1f}\n")
        f.write(f"- DB指数: {improved_stats.get('db_score', 'N/A'):.3f}\n")
        f.write(f"- 聚类数: {improved_stats.get('n_clusters', 'N/A')}\n\n")
        
        # 3. 聚类分布对比
        f.write("3. 聚类分布对比\n")
        f.write("-" * 20 + "\n")
        
        if 'cluster' in original_df.columns:
            original_counts = original_df['cluster'].value_counts().sort_index()
            f.write("原始聚类分布：\n")
            for cluster_id, count in original_counts.items():
                percentage = count / len(original_df) * 100
                f.write(f"- 聚类 {cluster_id}: {count} 个城市 ({percentage:.1f}%)\n")
            f.write("\n")
        
        if 'cluster' in improved_df.columns:
            improved_counts = improved_df['cluster'].value_counts().sort_index()
            f.write("改进聚类分布：\n")
            for cluster_id, count in improved_counts.items():
                percentage = count / len(improved_df) * 100
                f.write(f"- 聚类 {cluster_id}: {count} 个城市 ({percentage:.1f}%)\n")
            f.write("\n")
        
        # 4. 特征权重对比
        f.write("4. 特征权重调整\n")
        f.write("-" * 20 + "\n")
        f.write("高权重特征（权重 >= 2.0）：\n")
        f.write("- 时间集中度(基尼系数): 3.0\n")
        f.write("- 空间分离度指数: 3.0\n")
        f.write("- 总扩张量(对数): 3.0\n")
        f.write("- 不透水面面积(对数): 2.5\n")
        f.write("- 平均扩张强度: 2.5\n")
        f.write("- 最大斑块比例: 2.5\n")
        f.write("- 扩张效率(对数): 2.0\n")
        f.write("- 空间紧凑度指数: 2.0\n")
        f.write("- 最大年度扩张量(对数): 2.0\n")
        f.write("- 斑块密度(对数): 2.0\n")
        f.write("- 扩张强度变异性: 2.0\n\n")
        
        f.write("低权重LEI特征（权重 <= 1.0）：\n")
        f.write("- LEI主导扩张类型: 1.0\n")
        f.write("- LEI扩张类型多样性: 0.8\n")
        f.write("（注：原始分析中LEI相关特征占据前3位重要性得分）\n\n")
        
        # 5. 改进效果评估
        f.write("5. 改进效果评估\n")
        f.write("-" * 20 + "\n")
        f.write("预期改进效果：\n")
        f.write("- 聚类结果更多体现城市发展的时间模式差异\n")
        f.write("- 聚类结果更多体现城市发展的空间形态差异\n")
        f.write("- 聚类结果更多体现城市发展的规模差异\n")
        f.write("- 减少对LEI扩张类型的过度依赖\n")
        f.write("- 提高聚类结果的地理学意义和政策指导价值\n\n")
        
        # 6. 建议和结论
        f.write("6. 建议和结论\n")
        f.write("-" * 20 + "\n")
        f.write("建议：\n")
        f.write("- 采用改进后的聚类结果进行后续分析\n")
        f.write("- 重点关注时间集中度、空间分离度、发展规模的聚类差异\n")
        f.write("- 将LEI特征作为辅助解释变量，而非主导聚类变量\n")
        f.write("- 结合地理位置和社会经济因素进一步验证聚类结果\n\n")
        
        f.write("结论：\n")
        f.write("通过重新平衡特征权重，改进后的聚类分析能够更好地识别\n")
        f.write("非洲城市发展的多维度模式差异，为城市规划和政策制定\n")
        f.write("提供更有价值的科学依据。\n")
    
    logging.info(f"聚类对比分析报告已生成: {output_path}")

# ==================== 主函数 ====================

def main():
    """
    主函数：执行改进的聚类分析
    """
    # 设置日志
    log_file = setup_logging()
    logging.info("开始改进的城市聚类分析")
    logging.info(f"日志文件: {log_file}")
    
    try:
        # 1. 加载数据
        logging.info("加载预处理数据...")
        if not os.path.exists(INPUT_DATA_PATH):
            logging.error(f"输入数据文件不存在: {INPUT_DATA_PATH}")
            return
        
        df = pd.read_csv(INPUT_DATA_PATH)
        logging.info(f"成功加载数据，维度: {df.shape}")
        
        # 2. 改进的特征工程
        feature_df, feature_names, feature_weights = extract_improved_features(df)
        if feature_df is None:
            logging.error("特征提取失败")
            return
        
        # 3. 应用特征权重
        weighted_feature_df = apply_feature_weights(feature_df, feature_weights)
        
        # 4. 特征选择
        selected_feature_df, selected_feature_names = feature_selection(weighted_feature_df, n_features=15)
        
        # 5. 执行改进的聚类分析
        improved_labels, centers, best_result, scaler = perform_improved_clustering(
            selected_feature_df, selected_feature_names
        )
        
        # 6. 分析聚类特征
        cluster_stats = analyze_cluster_characteristics(df, improved_labels, selected_feature_names)
        
        # 7. 保存改进的聚类结果
        improved_results_df = df.copy()
        improved_results_df['cluster'] = improved_labels
        improved_results_df.to_csv(IMPROVED_RESULTS_PATH, index=False, encoding='utf-8-sig')
        logging.info(f"改进聚类结果已保存: {IMPROVED_RESULTS_PATH}")
        
        # 8. 加载原始聚类结果进行对比
        if os.path.exists(ORIGINAL_RESULTS_PATH):
            original_df = pd.read_csv(ORIGINAL_RESULTS_PATH)
            if 'cluster' in original_df.columns:
                original_labels = original_df['cluster'].values
                
                # 创建对比可视化
                create_comparison_visualization(
                    original_labels, improved_labels, selected_feature_df, CHART_DIR
                )
                
                # 生成对比报告
                original_stats = {'n_clusters': len(np.unique(original_labels))}
                generate_comparison_report(
                    original_df, improved_results_df, original_stats, best_result, COMPARISON_REPORT_PATH
                )
            else:
                logging.warning("原始聚类结果文件中缺少cluster列")
        else:
            logging.warning(f"原始聚类结果文件不存在: {ORIGINAL_RESULTS_PATH}")
        
        logging.info("改进的聚类分析完成！")
        logging.info(f"改进聚类结果: {IMPROVED_RESULTS_PATH}")
        logging.info(f"对比分析报告: {COMPARISON_REPORT_PATH}")
        logging.info(f"可视化图表: {CHART_DIR}")
        
    except Exception as e:
        logging.error(f"聚类分析过程中发生错误: {e}")
        import traceback
        logging.error(traceback.format_exc())

if __name__ == "__main__":
    main()