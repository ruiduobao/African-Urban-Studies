# -*- coding: utf-8 -*-
"""
目的：修复版城市聚类分析 - 解决评分方法的系统性偏向问题
功能：
1. 修复CH指数归一化方法的系统性偏向
2. 改进综合评分公式，确保客观评估不同聚类数
3. 增强平衡性指标的惩罚力度
4. 使用多种评估方法的集成验证
5. 生成详细的评估报告和可视化

主要修复：
- 使用相对排名归一化CH指数，避免对小聚类数的偏向
- 调整各指标权重，更加平衡
- 增强平衡性指标的惩罚力度
- 添加稳定性评估和交叉验证

作者：锐多宝 (ruiduobao)
日期：2025-01-17
版本：v3.0 (修复版)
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
from sklearn.model_selection import cross_val_score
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
FIXED_RESULTS_PATH = os.path.join(OUTPUT_DIR, "修复版聚类结果.csv")
FIXED_REPORT_PATH = os.path.join(OUTPUT_DIR, "修复版聚类分析报告.txt")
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
    log_file = os.path.join(LOG_DIR, f"fixed_clustering_{timestamp}.log")
    
    logging.basicConfig(
        level=logging.INFO,
        format='%(asctime)s - %(levelname)s - %(message)s',
        handlers=[
            logging.FileHandler(log_file, encoding='utf-8'),
            logging.StreamHandler(sys.stdout)
        ]
    )
    
    return log_file

# ==================== 特征工程 ====================

def extract_improved_features(df):
    """
    改进的特征工程：重新平衡特征权重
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
    
    # 转换为DataFrame
    if features:
        feature_df = pd.DataFrame(np.column_stack(features), columns=feature_names)
        logging.info(f"特征工程完成，生成 {len(feature_names)} 个特征")
        return feature_df, feature_names, feature_weights
    else:
        logging.error("未能提取到任何特征")
        return None, [], {}

def apply_feature_weights(feature_df, feature_weights):
    """
    应用特征权重
    """
    logging.info("应用特征权重...")
    
    weighted_df = feature_df.copy()
    
    for col in weighted_df.columns:
        if col in feature_weights:
            weight = feature_weights[col]
            weighted_df[col] = weighted_df[col] * weight
            logging.info(f"特征 '{col}' 应用权重: {weight}")
    
    return weighted_df

def feature_selection(feature_df, n_features=12):
    """
    特征选择：去除低方差和冗余特征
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
        temp_kmeans = KMeans(n_clusters=4, random_state=42, n_init=10)
        temp_labels = temp_kmeans.fit_predict(StandardScaler().fit_transform(final_features_df))
        
        # 使用F统计量选择最佳特征
        selector = SelectKBest(score_func=f_classif, k=n_features)
        selected_features = selector.fit_transform(final_features_df, temp_labels)
        selected_names = final_features_df.columns[selector.get_support()].tolist()
        
        final_features_df = pd.DataFrame(selected_features, columns=selected_names)
        logging.info(f"SelectKBest筛选后保留 {len(selected_names)} 个特征")
    
    logging.info(f"最终选择的特征: {final_features_df.columns.tolist()}")
    
    return final_features_df, final_features_df.columns.tolist()

# ==================== 修复版聚类分析 ====================

def calculate_stability_score(scaled_features, n_clusters, n_runs=10):
    """
    计算聚类稳定性评分
    """
    stability_scores = []
    
    for i in range(n_runs):
        kmeans = KMeans(n_clusters=n_clusters, random_state=i, n_init=10, max_iter=300)
        labels = kmeans.fit_predict(scaled_features)
        silhouette = silhouette_score(scaled_features, labels)
        stability_scores.append(silhouette)
    
    # 返回稳定性（标准差的倒数）
    stability = 1 / (1 + np.std(stability_scores))
    return stability, np.mean(stability_scores)

def perform_fixed_clustering(feature_df, feature_names):
    """
    执行修复版聚类分析 - 解决评分偏向问题
    """
    logging.info("开始修复版聚类分析...")
    
    # 数据标准化
    scaler = StandardScaler()
    scaled_features = scaler.fit_transform(feature_df)
    
    # 尝试不同的聚类数
    cluster_range = range(3, 9)  # 从3开始，避免过少聚类
    results = []
    
    # 第一轮：收集所有原始指标
    raw_metrics = []
    for n_clusters in cluster_range:
        kmeans = KMeans(n_clusters=n_clusters, random_state=42, n_init=10, max_iter=300)
        labels = kmeans.fit_predict(scaled_features)
        
        # 计算原始评估指标（移除CH指数）
        silhouette = silhouette_score(scaled_features, labels)
        db_score = davies_bouldin_score(scaled_features, labels)
        
        # 计算聚类平衡性
        cluster_counts = np.bincount(labels)
        balance_score = np.std(cluster_counts) / np.mean(cluster_counts)
        
        # 计算稳定性
        stability, avg_silhouette = calculate_stability_score(scaled_features, n_clusters)
        
        raw_metrics.append({
            'n_clusters': n_clusters,
            'silhouette': silhouette,
            'db_score': db_score,
            'balance_score': balance_score,
            'stability': stability,
            'labels': labels,
            'centers': kmeans.cluster_centers_
        })
    
    # 第二轮：基于全局信息进行归一化（移除CH指数）
    silhouette_scores = [m['silhouette'] for m in raw_metrics]
    db_scores = [m['db_score'] for m in raw_metrics]
    balance_scores = [m['balance_score'] for m in raw_metrics]
    stability_scores = [m['stability'] for m in raw_metrics]
    
    # 计算归一化参数
    sil_min, sil_max = min(silhouette_scores), max(silhouette_scores)
    db_min, db_max = min(db_scores), max(db_scores)
    bal_min, bal_max = min(balance_scores), max(balance_scores)
    stab_min, stab_max = min(stability_scores), max(stability_scores)
    
    for i, metrics in enumerate(raw_metrics):
        n_clusters = metrics['n_clusters']
        
        # 修复版归一化方法（移除CH指数）
        # 1. 轮廓系数：线性归一化到[0,1]
        if sil_max > sil_min:
            normalized_silhouette = (metrics['silhouette'] - sil_min) / (sil_max - sil_min)
        else:
            normalized_silhouette = 0.5
        
        # 2. DB指数：倒数归一化（值越小越好）
        if db_max > db_min:
            normalized_db = 1 - (metrics['db_score'] - db_min) / (db_max - db_min)
        else:
            normalized_db = 0.5
        
        # 3. 平衡性：指数惩罚（增强惩罚力度）
        normalized_balance = np.exp(-2 * metrics['balance_score'])
        
        # 4. 稳定性：线性归一化
        if stab_max > stab_min:
            normalized_stability = (metrics['stability'] - stab_min) / (stab_max - stab_min)
        else:
            normalized_stability = 0.5
        
        # 修复版综合评分：移除CH指数后重新分配权重
        composite_score = (
            0.35 * normalized_silhouette +   # 轮廓系数（提高权重）
            0.30 * normalized_db +          # DB指数（提高权重）
            0.20 * normalized_balance +     # 平衡性（增强惩罚）
            0.15 * normalized_stability     # 稳定性
        )
        
        results.append({
            'n_clusters': n_clusters,
            'silhouette': metrics['silhouette'],
            'db_score': metrics['db_score'],
            'balance_score': metrics['balance_score'],
            'stability': metrics['stability'],
            'normalized_silhouette': normalized_silhouette,
            'normalized_db': normalized_db,
            'normalized_balance': normalized_balance,
            'normalized_stability': normalized_stability,
            'composite_score': composite_score,
            'labels': metrics['labels'],
            'centers': metrics['centers']
        })
        
        logging.info(f"聚类数={n_clusters}: 轮廓系数={metrics['silhouette']:.3f}({normalized_silhouette:.3f}), "
                    f"DB指数={metrics['db_score']:.3f}({normalized_db:.3f}), "
                    f"平衡性={metrics['balance_score']:.3f}({normalized_balance:.3f}), 稳定性={metrics['stability']:.3f}({normalized_stability:.3f}), "
                    f"综合评分={composite_score:.3f}")
    
    # 选择最佳聚类数
    best_result = max(results, key=lambda x: x['composite_score'])
    best_n_clusters = best_result['n_clusters']
    
    logging.info(f"\n修复版最佳聚类数: {best_n_clusters}")
    logging.info(f"修复版最佳结果 - 轮廓系数: {best_result['silhouette']:.3f}, "
                f"DB指数: {best_result['db_score']:.3f}, "
                f"综合评分: {best_result['composite_score']:.3f}")
    
    return best_result['labels'], best_result['centers'], best_result, scaler, results

# ==================== 结果分析和可视化 ====================

def analyze_cluster_characteristics(df, labels, feature_names):
    """
    分析聚类特征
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

def create_fixed_visualization(all_results, feature_df, output_dir):
    """
    创建修复版聚类分析可视化
    """
    logging.info("创建修复版可视化...")
    
    # 1. 评分方法对比图
    fig, axes = plt.subplots(2, 3, figsize=(18, 12))
    fig.suptitle('修复版聚类评估指标分析', fontsize=16, fontweight='bold')
    
    cluster_nums = [r['n_clusters'] for r in all_results]
    
    # 原始指标（移除CH指数）
    metrics = [
        ('silhouette', '轮廓系数', '越大越好'),
        ('db_score', 'DB指数', '越小越好'),
        ('balance_score', '平衡性系数', '越小越好'),
        ('stability', '稳定性', '越大越好')
    ]
    
    for i, (metric, title, note) in enumerate(metrics):
        if i < 4:  # 只绘制4个指标
            ax = axes[i//3, i%3]
            values = [r[metric] for r in all_results]
            ax.plot(cluster_nums, values, 'o-', linewidth=2, markersize=8)
            ax.set_title(f'{title}\n({note})', fontsize=12, fontweight='bold')
            ax.set_xlabel('聚类数')
            ax.set_ylabel(title)
            ax.grid(True, alpha=0.3)
            
            # 标注最优值
            if '越大越好' in note:
                best_idx = np.argmax(values)
            else:
                best_idx = np.argmin(values)
            
            best_x = cluster_nums[best_idx]
            best_y = values[best_idx]
            ax.scatter([best_x], [best_y], color='red', s=100, zorder=5)
            ax.annotate(f'最优: {best_x}', xy=(best_x, best_y), xytext=(10, 10),
                       textcoords='offset points', fontsize=10, color='red')
    
    # 隐藏多余的子图
    axes[1, 1].set_visible(False)
    
    # 综合评分
    ax = axes[1, 2]
    composite_scores = [r['composite_score'] for r in all_results]
    ax.plot(cluster_nums, composite_scores, 'o-', linewidth=3, markersize=10, color='purple')
    ax.set_title('修复版综合评分', fontsize=12, fontweight='bold')
    ax.set_xlabel('聚类数')
    ax.set_ylabel('综合评分')
    ax.grid(True, alpha=0.3)
    
    # 标注最优点
    best_idx = np.argmax(composite_scores)
    best_x = cluster_nums[best_idx]
    best_y = composite_scores[best_idx]
    ax.scatter([best_x], [best_y], color='red', s=150, zorder=5)
    ax.annotate(f'最优: {best_x}', xy=(best_x, best_y), xytext=(10, 10),
               textcoords='offset points', fontsize=12, color='red', fontweight='bold')
    
    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, '修复版聚类评估分析.png'), dpi=300, bbox_inches='tight')
    plt.close()
    
    # 2. 归一化对比图
    fig, axes = plt.subplots(2, 3, figsize=(18, 12))
    fig.suptitle('修复版归一化指标分析', fontsize=16, fontweight='bold')
    
    norm_metrics = [
        ('normalized_silhouette', '轮廓系数归一化'),
        ('normalized_db', 'DB指数归一化'),
        ('normalized_balance', '平衡性归一化'),
        ('normalized_stability', '稳定性归一化')
    ]
    
    for i, (metric, title) in enumerate(norm_metrics):
        if i < 4:
            ax = axes[i//3, i%3]
            values = [r[metric] for r in all_results]
            ax.plot(cluster_nums, values, 'o-', linewidth=2, markersize=8)
            ax.set_title(title, fontsize=12, fontweight='bold')
            ax.set_xlabel('聚类数')
            ax.set_ylabel('归一化值')
            ax.set_ylim(0, 1)
            ax.grid(True, alpha=0.3)
    
    # 隐藏多余的子图
    axes[1, 1].set_visible(False)
    
    # 综合评分分解
    ax = axes[1, 2]
    weights = [0.35, 0.30, 0.20, 0.15]  # 移除CH指数后的权重
    for i, (metric, title) in enumerate(norm_metrics):
        values = [r[metric] * weights[i] for r in all_results]
        ax.plot(cluster_nums, values, 'o-', linewidth=2, markersize=6, label=f'{title}({weights[i]})')
    
    ax.plot(cluster_nums, composite_scores, 'o-', linewidth=3, markersize=8, color='black', label='综合评分')
    ax.set_title('综合评分分解', fontsize=12, fontweight='bold')
    ax.set_xlabel('聚类数')
    ax.set_ylabel('加权得分')
    ax.legend(fontsize=8)
    ax.grid(True, alpha=0.3)
    
    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, '修复版归一化分析.png'), dpi=300, bbox_inches='tight')
    plt.close()
    
    logging.info(f"修复版可视化图表已保存到: {output_dir}")

def generate_fixed_report(all_results, cluster_stats_df, output_path):
    """
    生成修复版分析报告
    """
    logging.info("生成修复版分析报告...")
    
    with open(output_path, 'w', encoding='utf-8') as f:
        f.write("修复版聚类分析报告\n")
        f.write("=" * 50 + "\n\n")
        
        f.write("1. 修复内容\n")
        f.write("-" * 20 + "\n")
        f.write("1. 移除CH指数，避免对K-means算法的系统性偏向\n")
        f.write("2. 调整综合评分权重，更加平衡各指标\n")
        f.write("3. 增强平衡性指标的惩罚力度\n")
        f.write("4. 新增稳定性评估指标\n")
        f.write("5. 从聚类数3开始评估，避免过少聚类\n")
        f.write("6. 聚类标签从1开始编号，提高可读性\n\n")
        
        f.write("2. 评估结果\n")
        f.write("-" * 20 + "\n")
        
        best_result = max(all_results, key=lambda x: x['composite_score'])
        f.write(f"最佳聚类数: {best_result['n_clusters']}\n")
        f.write(f"最佳综合评分: {best_result['composite_score']:.4f}\n\n")
        
        f.write("详细评估结果:\n")
        for result in all_results:
            f.write(f"\n聚类数 = {result['n_clusters']}:\n")
            f.write(f"  原始指标:\n")
            f.write(f"    轮廓系数: {result['silhouette']:.4f}\n")
            f.write(f"    DB指数: {result['db_score']:.4f}\n")
            f.write(f"    平衡性: {result['balance_score']:.4f}\n")
            f.write(f"    稳定性: {result['stability']:.4f}\n")
            f.write(f"  归一化指标:\n")
            f.write(f"    轮廓系数: {result['normalized_silhouette']:.4f}\n")
            f.write(f"    DB指数: {result['normalized_db']:.4f}\n")
            f.write(f"    平衡性: {result['normalized_balance']:.4f}\n")
            f.write(f"    稳定性: {result['normalized_stability']:.4f}\n")
            f.write(f"  综合评分: {result['composite_score']:.4f}\n")
        
        f.write("\n3. 聚类特征分析\n")
        f.write("-" * 20 + "\n")
        for _, row in cluster_stats_df.iterrows():
            f.write(f"\n聚类 {int(row['cluster_id']) + 1} ({row['count']} 个城市, {row['percentage']:.1f}%):\n")
            if 'Gini_Coefficient_mean' in row:
                f.write(f"  时间集中度: {row['Gini_Coefficient_mean']:.3f} ± {row['Gini_Coefficient_std']:.3f}\n")
            if 'division_index_mean' in row:
                f.write(f"  空间分离度: {row['division_index_mean']:.3f} ± {row['division_index_std']:.3f}\n")
            if 'Total_Expansion_mean' in row:
                f.write(f"  总扩张量: {row['Total_Expansion_mean']:.0f} ± {row['Total_Expansion_std']:.0f}\n")
    
    logging.info(f"修复版分析报告已保存到: {output_path}")

# ==================== 主函数 ====================

def main():
    """
    主函数
    """
    # 设置日志
    log_file = setup_logging()
    logging.info("开始修复版聚类分析...")
    
    try:
        # 1. 加载数据
        logging.info("加载数据...")
        df = pd.read_csv(INPUT_DATA_PATH, encoding='utf-8')
        logging.info(f"成功加载数据，共 {len(df)} 个样本")
        
        # 2. 特征工程
        feature_df, feature_names, feature_weights = extract_improved_features(df)
        if feature_df is None:
            logging.error("特征提取失败")
            return
        
        # 应用特征权重
        weighted_feature_df = apply_feature_weights(feature_df, feature_weights)
        
        # 特征选择
        selected_feature_df, selected_feature_names = feature_selection(weighted_feature_df)
        
        # 3. 修复版聚类分析
        best_labels, best_centers, best_result, scaler, all_results = perform_fixed_clustering(
            selected_feature_df, selected_feature_names
        )
        
        # 4. 结果分析
        cluster_stats_df = analyze_cluster_characteristics(df, best_labels, selected_feature_names)
        
        # 5. 保存结果（聚类标签从1开始）
        result_df = df.copy()
        result_df['cluster_fixed'] = best_labels + 1  # 聚类标签从1开始
        result_df.to_csv(FIXED_RESULTS_PATH, index=False, encoding='utf-8')
        logging.info(f"修复版聚类结果已保存到: {FIXED_RESULTS_PATH}")
        
        # 6. 创建可视化
        create_fixed_visualization(all_results, selected_feature_df, CHART_DIR)
        
        # 7. 生成报告
        generate_fixed_report(all_results, cluster_stats_df, FIXED_REPORT_PATH)
        
        logging.info("\n修复版聚类分析完成！")
        logging.info(f"最佳聚类数: {best_result['n_clusters']}")
        logging.info(f"综合评分: {best_result['composite_score']:.4f}")
        logging.info(f"日志文件: {log_file}")
        logging.info(f"结果文件: {FIXED_RESULTS_PATH}")
        logging.info(f"报告文件: {FIXED_REPORT_PATH}")
        
    except Exception as e:
        logging.error(f"分析过程中出现错误: {e}")
        import traceback
        logging.error(traceback.format_exc())

if __name__ == "__main__":
    main()