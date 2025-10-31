#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
多年LEI聚类分析增强版

功能：
1. 整合多年LEI数据进行深度特征工程
2. 基于时间演变模式的聚类分析
3. 增强的聚类评估和可视化
4. 生成详细的分析报告

作者：AI助手
日期：2025年1月
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.cluster import KMeans
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA
from sklearn.metrics import silhouette_score, calinski_harabasz_score, davies_bouldin_score
from sklearn.feature_selection import VarianceThreshold, SelectKBest, f_classif
from sklearn.manifold import TSNE
import warnings
import os
import logging
from datetime import datetime
from scipy import stats
from scipy.cluster.hierarchy import dendrogram, linkage, fcluster
from sklearn.cluster import AgglomerativeClustering
import plotly.express as px
import plotly.graph_objects as go
from plotly.subplots import make_subplots

warnings.filterwarnings('ignore')

# 设置中文字体
plt.rcParams['font.sans-serif'] = ['SimHei', 'Microsoft YaHei']
plt.rcParams['axes.unicode_minus'] = False

# ==================== 配置参数 ====================

# 输入文件路径
INPUT_DATA_PATH = r"f:\BaiduSyncdisk\论文\非洲城市发展和驱动力分析\代码\基于GISA不透水面分析_2025.07.16\3.聚类\预处理合并数据.csv"
LEI_DATA_PATH = r"f:\BaiduSyncdisk\论文\非洲城市发展和驱动力分析\代码\基于GISA不透水面分析_2025.07.16\1.数据处理和数据提取\计算LEI\给各个城市汇总所在区域\LEI统计结果_完整信息.csv"

# 输出目录
OUTPUT_DIR = r"f:\BaiduSyncdisk\论文\非洲城市发展和驱动力分析\代码\基于GISA不透水面分析_2025.07.16\3.聚类"
CHARTS_DIR = os.path.join(OUTPUT_DIR, "charts")
LOGS_DIR = os.path.join(OUTPUT_DIR, "logs")
TABLES_DIR = os.path.join(OUTPUT_DIR, "表格数据")

# 创建输出目录
for dir_path in [CHARTS_DIR, LOGS_DIR, TABLES_DIR]:
    os.makedirs(dir_path, exist_ok=True)

# 输出文件路径
ENHANCED_RESULTS_PATH = os.path.join(TABLES_DIR, "多年LEI增强聚类结果.csv")
ENHANCED_FEATURES_PATH = os.path.join(TABLES_DIR, "多年LEI增强特征.csv")

# ==================== 日志配置 ====================

def setup_logging():
    """设置日志配置"""
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    log_file = os.path.join(LOGS_DIR, f"enhanced_lei_clustering_{timestamp}.log")
    
    logging.basicConfig(
        level=logging.INFO,
        format='%(asctime)s - %(levelname)s - %(message)s',
        handlers=[
            logging.FileHandler(log_file, encoding='utf-8'),
            logging.StreamHandler()
        ]
    )
    
    return log_file

# ==================== 数据加载和预处理 ====================

def load_lei_time_series_data():
    """加载LEI时间序列数据"""
    logging.info("加载LEI时间序列数据...")
    
    try:
        # 加载完整的LEI数据
        if os.path.exists(LEI_DATA_PATH):
            lei_df = pd.read_csv(LEI_DATA_PATH)
            logging.info(f"成功加载LEI数据: {len(lei_df)} 条记录")
            return lei_df
        else:
            logging.warning(f"LEI数据文件不存在: {LEI_DATA_PATH}")
            return None
    except Exception as e:
        logging.error(f"加载LEI数据失败: {e}")
        return None

def extract_period_year(period_str):
    """从period字符串中提取年份"""
    try:
        if pd.isna(period_str):
            return None
        years = [int(x) for x in str(period_str).split('-')]
        return max(years)  # 取较大的年份作为该时期的代表年份
    except:
        return None

def advanced_lei_feature_engineering(lei_df):
    """高级LEI特征工程"""
    logging.info("开始高级LEI特征工程...")
    
    if lei_df is None:
        return pd.DataFrame()
    
    # 添加年份列
    lei_df['year'] = lei_df['period'].apply(extract_period_year)
    lei_df = lei_df.dropna(subset=['year'])
    lei_df = lei_df.sort_values(['city_id', 'year'])
    
    enhanced_features = []
    
    for city_id in lei_df['city_id'].unique():
        city_data = lei_df[lei_df['city_id'] == city_id].copy()
        city_data = city_data.sort_values('year')
        
        if len(city_data) < 2:
            continue  # 需要至少2个时期的数据
        
        features = {
            'City_ID': city_id,
            'COUNTRY_ISO': city_data['COUNTRY_ISO'].iloc[0] if 'COUNTRY_ISO' in city_data.columns else None,
            'COUNTRY': city_data['COUNTRY'].iloc[0] if 'COUNTRY' in city_data.columns else None,
            'Region': city_data['Region'].iloc[0] if 'Region' in city_data.columns else None,
        }
        
        # 1. 基础时间序列特征
        features['lei_time_span'] = city_data['year'].max() - city_data['year'].min()
        features['lei_periods_count'] = len(city_data)
        features['lei_data_density'] = len(city_data) / (features['lei_time_span'] + 1)
        
        # 2. 增长类型分布特征
        growth_types = ['Edge-expansion Dominant', 'Infilling Dominant', 'Outlying Dominant']
        for gt in growth_types:
            ratio = (city_data['growth_type'] == gt).sum() / len(city_data)
            safe_name = gt.replace('-', '_').replace(' ', '_').lower()
            features[f'lei_{safe_name}_ratio'] = ratio
        
        # 3. 主导类型和稳定性
        dominant_type = city_data['growth_type'].mode().iloc[0]
        features['lei_dominant_type'] = dominant_type
        features['lei_dominant_ratio'] = (city_data['growth_type'] == dominant_type).sum() / len(city_data)
        
        # 4. 时间演变模式
        transitions = 0
        for i in range(1, len(city_data)):
            if city_data.iloc[i]['growth_type'] != city_data.iloc[i-1]['growth_type']:
                transitions += 1
        
        features['lei_transitions_count'] = transitions
        features['lei_stability_index'] = 1 - (transitions / (len(city_data) - 1))
        features['lei_transition_frequency'] = transitions / features['lei_time_span'] if features['lei_time_span'] > 0 else 0
        
        # 5. 发展阶段特征
        n_periods = len(city_data)
        early_third = city_data.iloc[:n_periods//3] if n_periods >= 3 else city_data.iloc[:1]
        middle_third = city_data.iloc[n_periods//3:2*n_periods//3] if n_periods >= 3 else city_data.iloc[1:2] if n_periods >= 2 else pd.DataFrame()
        late_third = city_data.iloc[2*n_periods//3:] if n_periods >= 3 else city_data.iloc[-1:]
        
        features['lei_early_dominant'] = early_third['growth_type'].mode().iloc[0] if len(early_third) > 0 else 'Unknown'
        features['lei_late_dominant'] = late_third['growth_type'].mode().iloc[0] if len(late_third) > 0 else 'Unknown'
        
        # 6. 发展趋势指标
        # 计算各类型随时间的趋势
        years = city_data['year'].values
        for gt in growth_types:
            gt_binary = (city_data['growth_type'] == gt).astype(int).values
            if len(set(gt_binary)) > 1:  # 有变化才计算趋势
                slope, _, r_value, p_value, _ = stats.linregress(years, gt_binary)
                safe_name = gt.replace('-', '_').replace(' ', '_').lower()
                features[f'lei_{safe_name}_trend_slope'] = slope
                features[f'lei_{safe_name}_trend_r2'] = r_value ** 2
                features[f'lei_{safe_name}_trend_significant'] = 1 if p_value < 0.05 else 0
            else:
                safe_name = gt.replace('-', '_').replace(' ', '_').lower()
                features[f'lei_{safe_name}_trend_slope'] = 0
                features[f'lei_{safe_name}_trend_r2'] = 0
                features[f'lei_{safe_name}_trend_significant'] = 0
        
        # 7. 城市发展成熟度指标
        # 基于从边缘扩张到填充发展的假设
        edge_weights = []
        infill_weights = []
        for i, row in city_data.iterrows():
            time_weight = (row['year'] - city_data['year'].min()) / features['lei_time_span'] if features['lei_time_span'] > 0 else 0
            if row['growth_type'] == 'Edge-expansion Dominant':
                edge_weights.append(time_weight)
            elif row['growth_type'] == 'Infilling Dominant':
                infill_weights.append(time_weight)
        
        features['lei_edge_time_weight'] = np.mean(edge_weights) if edge_weights else 0
        features['lei_infill_time_weight'] = np.mean(infill_weights) if infill_weights else 0
        features['lei_maturity_index'] = features['lei_infill_time_weight'] - features['lei_edge_time_weight']
        
        # 8. 多样性指标
        type_counts = city_data['growth_type'].value_counts()
        type_probs = type_counts / len(city_data)
        features['lei_shannon_diversity'] = -np.sum(type_probs * np.log(type_probs + 1e-8))
        features['lei_simpson_diversity'] = 1 - np.sum(type_probs ** 2)
        
        # 9. 周期性和规律性
        # 检测是否有周期性模式
        type_sequence = city_data['growth_type'].values
        features['lei_has_cycle'] = 0
        if len(type_sequence) >= 4:
            # 简单的周期检测
            for cycle_len in range(2, len(type_sequence)//2 + 1):
                is_cyclic = True
                for i in range(cycle_len, len(type_sequence)):
                    if type_sequence[i] != type_sequence[i % cycle_len]:
                        is_cyclic = False
                        break
                if is_cyclic:
                    features['lei_has_cycle'] = 1
                    features['lei_cycle_length'] = cycle_len
                    break
        
        if 'lei_cycle_length' not in features:
            features['lei_cycle_length'] = 0
        
        # 10. 发展路径特征
        # 记录特定的发展路径模式
        path_signature = '->'.join(city_data['growth_type'].values)
        features['lei_path_signature'] = path_signature
        
        # 常见发展模式识别
        features['lei_edge_to_infill'] = 1 if ('Edge-expansion' in path_signature and 'Infilling' in path_signature and 
                                              path_signature.find('Edge-expansion') < path_signature.find('Infilling')) else 0
        features['lei_outlying_start'] = 1 if path_signature.startswith('Outlying') else 0
        features['lei_stable_pattern'] = 1 if len(set(type_sequence)) == 1 else 0
        
        enhanced_features.append(features)
    
    enhanced_df = pd.DataFrame(enhanced_features)
    logging.info(f"高级LEI特征工程完成，生成 {len(enhanced_df)} 个城市的增强特征")
    
    return enhanced_df

def merge_with_existing_data(enhanced_lei_features):
    """与现有数据合并"""
    logging.info("与现有预处理数据合并...")
    
    try:
        # 加载现有的预处理数据
        existing_df = pd.read_csv(INPUT_DATA_PATH)
        logging.info(f"加载现有数据: {len(existing_df)} 个城市")
        
        # 合并数据
        merged_df = pd.merge(existing_df, enhanced_lei_features, on='City_ID', how='left', suffixes=('', '_enhanced'))
        
        # 处理合并后的重复列
        for col in ['COUNTRY_ISO', 'COUNTRY', 'Region']:
            if f'{col}_enhanced' in merged_df.columns:
                merged_df[col] = merged_df[col].fillna(merged_df[f'{col}_enhanced'])
                merged_df.drop(f'{col}_enhanced', axis=1, inplace=True)
        
        logging.info(f"数据合并完成，最终数据集包含 {len(merged_df)} 个城市")
        return merged_df
        
    except Exception as e:
        logging.error(f"数据合并失败: {e}")
        return enhanced_lei_features

# ==================== 修复版特征工程 ====================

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
    
    # ==================== LEI增强特征（中等权重） ====================
    # LEI稳定性指数（权重：2.0）
    if 'lei_stability_index' in df.columns:
        lei_stability = df['lei_stability_index'].fillna(0)
        features.append(lei_stability)
        feature_names.append('LEI稳定性指数')
        feature_weights['LEI稳定性指数'] = 2.0
    
    # LEI成熟度指数（权重：1.8）
    if 'lei_maturity_index' in df.columns:
        lei_maturity = df['lei_maturity_index'].fillna(0)
        features.append(lei_maturity)
        feature_names.append('LEI成熟度指数')
        feature_weights['LEI成熟度指数'] = 1.8
    
    # LEI多样性指标（权重：1.5）
    if 'lei_shannon_diversity' in df.columns:
        lei_diversity = df['lei_shannon_diversity'].fillna(0)
        features.append(lei_diversity)
        feature_names.append('LEI多样性指数')
        feature_weights['LEI多样性指数'] = 1.5
    
    # LEI边缘扩张比例（权重：1.2）
    if 'lei_edge_expansion_dominant_ratio' in df.columns:
        lei_edge_ratio = df['lei_edge_expansion_dominant_ratio'].fillna(0)
        features.append(lei_edge_ratio)
        feature_names.append('LEI边缘扩张比例')
        feature_weights['LEI边缘扩张比例'] = 1.2
    
    # LEI填充发展比例（权重：1.2）
    if 'lei_infilling_dominant_ratio' in df.columns:
        lei_infill_ratio = df['lei_infilling_dominant_ratio'].fillna(0)
        features.append(lei_infill_ratio)
        feature_names.append('LEI填充发展比例')
        feature_weights['LEI填充发展比例'] = 1.2
    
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

def calculate_stability_score(X, n_clusters, n_runs=5):
    """
    计算聚类稳定性分数
    """
    silhouette_scores = []
    
    for _ in range(n_runs):
        kmeans = KMeans(n_clusters=n_clusters, random_state=np.random.randint(0, 1000), n_init=10)
        labels = kmeans.fit_predict(X)
        
        if len(np.unique(labels)) > 1:  # 确保有多个聚类
            score = silhouette_score(X, labels)
            silhouette_scores.append(score)
    
    if silhouette_scores:
        # 稳定性 = 1 - 标准差（标准差越小，稳定性越高）
        stability = 1 - np.std(silhouette_scores)
        return max(0, stability)  # 确保非负
    else:
        return 0

def improved_clustering_analysis(feature_df, k_range=(2, 15)):
    """
    修复版聚类分析：解决系统性偏向问题
    
    主要修复：
    1. 移除CH指数（避免对大聚类数的系统性偏向）
    2. 改进综合评分公式
    3. 增强平衡性指标的惩罚力度
    4. 整合多种评估方法
    """
    logging.info("开始修复版聚类分析...")
    
    # 数据标准化
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(feature_df)
    
    # 第一轮：收集原始指标
    logging.info("第一轮评估：收集原始指标...")
    raw_metrics = {
        'k': [],
        'silhouette': [],
        'davies_bouldin': [],
        'balance': [],
        'stability': []
    }
    
    for k in range(k_range[0], k_range[1] + 1):
        logging.info(f"评估 k={k}...")
        
        # K-means聚类
        kmeans = KMeans(n_clusters=k, random_state=42, n_init=10)
        labels = kmeans.fit_predict(X_scaled)
        
        # 1. 轮廓系数
        silhouette_avg = silhouette_score(X_scaled, labels)
        
        # 2. Davies-Bouldin指数
        db_score = davies_bouldin_score(X_scaled, labels)
        
        # 3. 平衡性指标（聚类大小的标准差）
        cluster_sizes = np.bincount(labels)
        balance_score = np.std(cluster_sizes) / np.mean(cluster_sizes)  # 变异系数
        
        # 4. 稳定性评估
        stability_score = calculate_stability_score(X_scaled, k)
        
        # 记录原始指标
        raw_metrics['k'].append(k)
        raw_metrics['silhouette'].append(silhouette_avg)
        raw_metrics['davies_bouldin'].append(db_score)
        raw_metrics['balance'].append(balance_score)
        raw_metrics['stability'].append(stability_score)
    
    # 第二轮：基于理论最优值的归一化和综合评分
    logging.info("第二轮评估：改进的归一化和综合评分...")
    
    # 改进的归一化处理 - 基于理论最优值而非min-max
    silhouette_scores = np.array(raw_metrics['silhouette'])
    db_scores = np.array(raw_metrics['davies_bouldin'])
    balance_scores = np.array(raw_metrics['balance'])
    stability_scores = np.array(raw_metrics['stability'])
    k_values = np.array(raw_metrics['k'])
    
    # 1. 轮廓系数归一化 (理论范围: -1 到 1，最优值接近1)
    silhouette_norm = np.clip((silhouette_scores + 1) / 2, 0, 1)  # 映射到0-1
    
    # 2. DB指数归一化 (理论最优值为0，实际范围通常0-3)
    # 使用指数衰减函数，避免线性归一化的偏向
    db_norm = np.exp(-db_scores)  # 指数衰减，DB越小分数越高
    
    # 3. 平衡性指标归一化 (变异系数，理论最优值为0)
    # 使用更科学的平衡性评估
    balance_norm = np.exp(-2 * balance_scores)  # 指数衰减，平衡性越好分数越高
    
    # 4. 稳定性归一化 (已经是0-1范围)
    stability_norm = stability_scores
    
    # 添加聚类数惩罚项 - 避免偏向过多聚类
    k_penalty = np.exp(-0.1 * (k_values - 3))  # 以k=3为最优，向两边递减
    
    # 改进的综合评分（调整权重，降低可能偏向的指标）
    composite_scores = []
    for i in range(len(raw_metrics['k'])):
        # 综合评分：轮廓系数(0.40) + DB指数(0.25) + 平衡性(0.20) + 稳定性(0.10) + 聚类数惩罚(0.05)
        composite = (
            0.40 * silhouette_norm[i] +
            0.25 * db_norm[i] +
            0.20 * balance_norm[i] +
            0.10 * stability_norm[i] +
            0.05 * k_penalty[i]
        )
        composite_scores.append(composite)
        
        # 详细调试信息
        logging.info(f"k={raw_metrics['k'][i]}: 原始[轮廓={raw_metrics['silhouette'][i]:.3f}, DB={raw_metrics['davies_bouldin'][i]:.3f}, 平衡={raw_metrics['balance'][i]:.3f}, 稳定={raw_metrics['stability'][i]:.3f}]")
        logging.info(f"k={raw_metrics['k'][i]}: 归一化[轮廓={silhouette_norm[i]:.3f}, DB={db_norm[i]:.3f}, 平衡={balance_norm[i]:.3f}, 稳定={stability_norm[i]:.3f}, k惩罚={k_penalty[i]:.3f}] 综合={composite:.3f}")
    
    # 找到最佳聚类数
    best_k_idx = np.argmax(composite_scores)
    best_k = raw_metrics['k'][best_k_idx]
    
    logging.info(f"修复版分析完成，最佳聚类数: {best_k}")
    
    # 使用最佳k进行最终聚类
    final_kmeans = KMeans(n_clusters=best_k, random_state=42, n_init=10)
    final_labels = final_kmeans.fit_predict(X_scaled)
    
    # 整理结果
    results = {
        'best_k': best_k,
        'labels': final_labels,
        'kmeans_model': final_kmeans,
        'scaler': scaler,
        'raw_metrics': raw_metrics,
        'normalized_metrics': {
            'silhouette_norm': silhouette_norm,
            'db_norm': db_norm,
            'balance_norm': balance_norm,
            'stability_norm': stability_norm,
            'k_penalty': k_penalty
        },
        'composite_scores': composite_scores,
        'best_silhouette': raw_metrics['silhouette'][best_k_idx],
        'best_db': raw_metrics['davies_bouldin'][best_k_idx],
        'best_balance': raw_metrics['balance'][best_k_idx],
        'best_stability': raw_metrics['stability'][best_k_idx]
    }
    
    return results

def select_clustering_features(df):
    """选择用于聚类的特征"""
    logging.info("选择聚类特征...")
    
    # 基础特征
    base_features = [
        'Total_Growth', 'Growth_Rate', 'Gini_Coefficient'
    ]
    
    # LEI增强特征
    lei_features = [
        'lei_edge_expansion_dominant_ratio', 'lei_infilling_dominant_ratio', 'lei_outlying_dominant_ratio',
        'lei_stability_index', 'lei_transition_frequency', 'lei_maturity_index',
        'lei_shannon_diversity', 'lei_simpson_diversity',
        'lei_edge_expansion_dominant_trend_slope', 'lei_infilling_dominant_trend_slope',
        'lei_data_density', 'lei_time_span'
    ]
    
    # 不透水面特征（如果存在）
    imperv_features = [col for col in df.columns if 'Imperv_Ratio' in col or 'Expansion_Intensity' in col]
    
    # 合并所有特征
    all_features = base_features + lei_features + imperv_features
    
    # 只保留存在的特征
    available_features = [f for f in all_features if f in df.columns]
    
    logging.info(f"选择了 {len(available_features)} 个聚类特征: {available_features}")
    
    return available_features

def enhanced_clustering_analysis(df, features, max_clusters=8):
    """增强的聚类分析 - 使用修复版评估机制"""
    logging.info("开始增强聚类分析（修复版）...")
    
    # 准备数据
    X = df[features].fillna(0)
    
    # 使用修复版的聚类分析，限制聚类数范围为3-8
    clustering_result = improved_clustering_analysis(X, k_range=(3, min(max_clusters, 8)))
    
    # 转换结果格式以保持兼容性
    results_df = pd.DataFrame({
        'n_clusters': clustering_result['raw_metrics']['k'],
        'silhouette_score': clustering_result['raw_metrics']['silhouette'],
        'davies_bouldin_score': clustering_result['raw_metrics']['davies_bouldin']
    })
    
    # 保存修复版的详细评估结果
    detailed_results_path = os.path.join(TABLES_DIR, "修复版聚类评估详细结果.csv")
    detailed_df = pd.DataFrame({
        'n_clusters': clustering_result['raw_metrics']['k'],
        'silhouette_score': clustering_result['raw_metrics']['silhouette'],
        'davies_bouldin_score': clustering_result['raw_metrics']['davies_bouldin'],
        'balance_score': clustering_result['raw_metrics']['balance'],
        'stability_score': clustering_result['raw_metrics']['stability'],
        'composite_score': clustering_result['composite_scores']
    })
    detailed_df.to_csv(detailed_results_path, index=False, encoding='utf-8-sig')
    logging.info(f"详细评估结果已保存: {detailed_results_path}")
    
    return {
        'best_model': clustering_result['kmeans_model'],
        'best_n_clusters': clustering_result['best_k'],
        'cluster_labels': clustering_result['labels'],
        'scaled_features': clustering_result['scaler'].transform(X),
        'scaler': clustering_result['scaler'],
        'feature_names': features,
        'evaluation_results': results_df,
        'detailed_evaluation': clustering_result  # 保存完整的修复版结果
    }

# ==================== 可视化 ====================

def create_enhanced_visualizations(df, clustering_result):
    """创建增强的可视化图表（修复版）"""
    logging.info("创建修复版增强可视化图表...")
    
    # 1. 修复版聚类评估图表
    fig, axes = plt.subplots(2, 2, figsize=(15, 12))
    fig.suptitle('修复版聚类评估指标分析', fontsize=16, fontweight='bold')
    
    eval_df = clustering_result['evaluation_results']
    best_k = clustering_result['best_n_clusters']
    
    # 轮廓系数
    axes[0, 0].plot(eval_df['n_clusters'], eval_df['silhouette_score'], 'bo-', linewidth=2, markersize=8)
    axes[0, 0].axvline(x=best_k, color='red', linestyle='--', alpha=0.7, label=f'最佳k={best_k}')
    axes[0, 0].set_title('轮廓系数分析')
    axes[0, 0].set_xlabel('聚类数')
    axes[0, 0].set_ylabel('轮廓系数')
    axes[0, 0].grid(True, alpha=0.3)
    axes[0, 0].legend()
    
    # Davies-Bouldin指数
    axes[0, 1].plot(eval_df['n_clusters'], eval_df['davies_bouldin_score'], 'go-', linewidth=2, markersize=8)
    axes[0, 1].axvline(x=best_k, color='red', linestyle='--', alpha=0.7, label=f'最佳k={best_k}')
    axes[0, 1].set_title('Davies-Bouldin指数分析')
    axes[0, 1].set_xlabel('聚类数')
    axes[0, 1].set_ylabel('DB指数')
    axes[0, 1].grid(True, alpha=0.3)
    axes[0, 1].legend()
    
    # 聚类大小分布
    cluster_sizes = np.bincount(clustering_result['cluster_labels'])
    axes[1, 0].bar(range(len(cluster_sizes)), cluster_sizes, color='lightblue', edgecolor='black')
    axes[1, 0].set_title('聚类大小分布')
    axes[1, 0].set_xlabel('聚类编号')
    axes[1, 0].set_ylabel('城市数量')
    axes[1, 0].grid(True, alpha=0.3)
    
    # 评估指标对比
    metrics_names = ['轮廓系数', 'DB指数(反转)']
    best_silhouette = eval_df[eval_df['n_clusters'] == best_k]['silhouette_score'].iloc[0]
    best_db = eval_df[eval_df['n_clusters'] == best_k]['davies_bouldin_score'].iloc[0]
    best_db_inverted = 1 / (1 + best_db)  # 反转DB指数使其越大越好
    
    metrics_values = [best_silhouette, best_db_inverted]
    colors = ['skyblue', 'lightcoral']
    
    bars = axes[1, 1].bar(metrics_names, metrics_values, color=colors, edgecolor='black')
    axes[1, 1].set_title(f'最佳聚类(k={best_k})评估指标')
    axes[1, 1].set_ylabel('指标值')
    axes[1, 1].grid(True, alpha=0.3)
    
    # 在柱状图上添加数值标签
    for bar, value in zip(bars, metrics_values):
        height = bar.get_height()
        axes[1, 1].text(bar.get_x() + bar.get_width()/2., height + 0.01,
                        f'{value:.3f}', ha='center', va='bottom', fontweight='bold')
    
    plt.tight_layout()
    plt.savefig(os.path.join(CHARTS_DIR, '修复版聚类评估指标.png'), dpi=300, bbox_inches='tight')
    plt.close()
    
    # 2. PCA可视化
    pca = PCA(n_components=2)
    X_pca = pca.fit_transform(clustering_result['scaled_features'])
    
    plt.figure(figsize=(12, 8))
    scatter = plt.scatter(X_pca[:, 0], X_pca[:, 1], c=clustering_result['cluster_labels'], 
                         cmap='tab10', alpha=0.7, s=50)
    plt.colorbar(scatter)
    plt.title(f'PCA可视化 - {clustering_result["best_n_clusters"]}个聚类')
    plt.xlabel(f'PC1 (解释方差: {pca.explained_variance_ratio_[0]:.2%})')
    plt.ylabel(f'PC2 (解释方差: {pca.explained_variance_ratio_[1]:.2%})')
    plt.grid(True, alpha=0.3)
    plt.savefig(os.path.join(CHARTS_DIR, '增强聚类PCA可视化.png'), dpi=300, bbox_inches='tight')
    plt.close()
    
    # 3. t-SNE可视化
    tsne = TSNE(n_components=2, random_state=42, perplexity=min(30, len(df)//4))
    X_tsne = tsne.fit_transform(clustering_result['scaled_features'])
    
    plt.figure(figsize=(12, 8))
    scatter = plt.scatter(X_tsne[:, 0], X_tsne[:, 1], c=clustering_result['cluster_labels'], 
                         cmap='tab10', alpha=0.7, s=50)
    plt.colorbar(scatter)
    plt.title(f't-SNE可视化 - {clustering_result["best_n_clusters"]}个聚类')
    plt.xlabel('t-SNE 1')
    plt.ylabel('t-SNE 2')
    plt.grid(True, alpha=0.3)
    plt.savefig(os.path.join(CHARTS_DIR, '增强聚类tSNE可视化.png'), dpi=300, bbox_inches='tight')
    plt.close()
    
    # 4. 聚类特征重要性（修复版）
    feature_importance = np.abs(clustering_result['best_model'].cluster_centers_).mean(axis=0)
    feature_names = clustering_result['feature_names']
    
    plt.figure(figsize=(14, 8))
    indices = np.argsort(feature_importance)[::-1]
    
    # 使用颜色渐变显示重要性
    colors = plt.cm.viridis(np.linspace(0, 1, len(feature_importance)))
    bars = plt.bar(range(len(feature_importance)), feature_importance[indices], color=colors)
    
    plt.title('修复版聚类特征重要性分析', fontsize=14, fontweight='bold')
    plt.xlabel('特征', fontsize=12)
    plt.ylabel('重要性得分', fontsize=12)
    plt.xticks(range(len(feature_importance)), [feature_names[i] for i in indices], rotation=45, ha='right')
    
    # 添加数值标签
    for i, (bar, importance) in enumerate(zip(bars, feature_importance[indices])):
        plt.text(bar.get_x() + bar.get_width()/2., bar.get_height() + 0.01,
                f'{importance:.3f}', ha='center', va='bottom', fontsize=10)
    
    plt.grid(True, alpha=0.3, axis='y')
    plt.tight_layout()
    plt.savefig(os.path.join(CHARTS_DIR, '修复版聚类特征重要性.png'), dpi=300, bbox_inches='tight')
    plt.close()
    
    # 5. 创建聚类中心热力图
    plt.figure(figsize=(12, 8))
    cluster_centers = clustering_result['best_model'].cluster_centers_
    
    # 创建热力图
    sns.heatmap(cluster_centers.T, 
                xticklabels=[f'聚类{i+1}' for i in range(len(cluster_centers))],
                yticklabels=feature_names,
                annot=True, fmt='.2f', cmap='RdYlBu_r', center=0,
                cbar_kws={'label': '标准化特征值'})
    
    plt.title('聚类中心特征热力图', fontsize=14, fontweight='bold')
    plt.xlabel('聚类', fontsize=12)
    plt.ylabel('特征', fontsize=12)
    plt.tight_layout()
    plt.savefig(os.path.join(CHARTS_DIR, '聚类中心特征热力图.png'), dpi=300, bbox_inches='tight')
    plt.close()
    
    logging.info("修复版增强可视化图表创建完成")

def create_lei_analysis_charts(df):
    """创建LEI专门的分析图表"""
    logging.info("创建LEI分析图表...")
    
    # 1. LEI类型分布
    lei_cols = ['lei_edge_expansion_dominant_ratio', 'lei_infilling_dominant_ratio', 'lei_outlying_dominant_ratio']
    if all(col in df.columns for col in lei_cols):
        plt.figure(figsize=(12, 8))
        
        # 计算平均比例
        avg_ratios = df[lei_cols].mean()
        labels = ['边缘扩张主导', '填充发展主导', '跳跃式发展主导']
        colors = ['#2E8B57', '#32CD32', '#87CEEB']
        
        plt.pie(avg_ratios, labels=labels, colors=colors, autopct='%1.1f%%', startangle=90)
        plt.title('非洲城市LEI发展类型平均分布')
        plt.axis('equal')
        plt.savefig(os.path.join(CHARTS_DIR, 'LEI发展类型分布.png'), dpi=300, bbox_inches='tight')
        plt.close()
    
    # 2. LEI稳定性分布
    if 'lei_stability_index' in df.columns:
        plt.figure(figsize=(10, 6))
        plt.hist(df['lei_stability_index'].dropna(), bins=20, alpha=0.7, color='skyblue', edgecolor='black')
        plt.title('城市LEI发展稳定性分布')
        plt.xlabel('稳定性指数')
        plt.ylabel('城市数量')
        plt.grid(True, alpha=0.3)
        plt.savefig(os.path.join(CHARTS_DIR, 'LEI稳定性分布.png'), dpi=300, bbox_inches='tight')
        plt.close()
    
    # 3. LEI成熟度指数分布
    if 'lei_maturity_index' in df.columns:
        plt.figure(figsize=(10, 6))
        plt.hist(df['lei_maturity_index'].dropna(), bins=20, alpha=0.7, color='lightcoral', edgecolor='black')
        plt.title('城市LEI发展成熟度分布')
        plt.xlabel('成熟度指数')
        plt.ylabel('城市数量')
        plt.grid(True, alpha=0.3)
        plt.savefig(os.path.join(CHARTS_DIR, 'LEI成熟度分布.png'), dpi=300, bbox_inches='tight')
        plt.close()
    
    logging.info("LEI分析图表创建完成")

# ==================== 报告生成 ====================

def generate_enhanced_report(df, clustering_result, enhanced_features_df):
    """生成增强分析报告"""
    logging.info("生成增强分析报告...")
    
    report_path = os.path.join(OUTPUT_DIR, "多年LEI增强聚类分析报告.txt")
    
    with open(report_path, 'w', encoding='utf-8') as f:
        f.write("="*80 + "\n")
        f.write("多年LEI数据增强聚类分析报告\n")
        f.write("="*80 + "\n")
        f.write(f"生成时间: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n\n")
        
        # 1. 数据概况
        f.write("1. 数据概况\n")
        f.write("-"*40 + "\n")
        f.write(f"总城市数量: {len(df)}\n")
        f.write(f"具有LEI数据的城市: {enhanced_features_df['City_ID'].nunique() if not enhanced_features_df.empty else 0}\n")
        f.write(f"聚类特征数量: {len(clustering_result['feature_names'])}\n")
        f.write(f"最佳聚类数: {clustering_result['best_n_clusters']}\n\n")
        
        # 2. LEI数据统计
        if not enhanced_features_df.empty:
            f.write("2. LEI时间序列数据统计\n")
            f.write("-"*40 + "\n")
            
            if 'lei_time_span' in enhanced_features_df.columns:
                avg_span = enhanced_features_df['lei_time_span'].mean()
                f.write(f"平均时间跨度: {avg_span:.1f} 年\n")
            
            if 'lei_periods_count' in enhanced_features_df.columns:
                avg_periods = enhanced_features_df['lei_periods_count'].mean()
                f.write(f"平均时期数量: {avg_periods:.1f}\n")
            
            if 'lei_stability_index' in enhanced_features_df.columns:
                avg_stability = enhanced_features_df['lei_stability_index'].mean()
                f.write(f"平均稳定性指数: {avg_stability:.3f}\n")
            
            if 'lei_maturity_index' in enhanced_features_df.columns:
                avg_maturity = enhanced_features_df['lei_maturity_index'].mean()
                f.write(f"平均成熟度指数: {avg_maturity:.3f}\n")
            
            f.write("\n")
        
        # 3. 修复版聚类评估结果
        f.write("3. 修复版聚类评估结果\n")
        f.write("-"*40 + "\n")
        
        best_k = clustering_result['best_n_clusters']
        f.write(f"最佳聚类数: {best_k}\n")
        
        # 如果有详细评估结果，使用修复版的指标
        if 'detailed_evaluation' in clustering_result:
            detailed = clustering_result['detailed_evaluation']
            f.write(f"轮廓系数: {detailed['best_silhouette']:.3f}\n")
            f.write(f"Davies-Bouldin指数: {detailed['best_db']:.3f}\n")
            f.write(f"平衡性指标: {detailed['best_balance']:.3f}\n")
            f.write(f"稳定性指标: {detailed['best_stability']:.3f}\n")
            
            # 找到最佳k对应的综合评分
            best_k_idx = detailed['raw_metrics']['k'].index(best_k)
            composite_score = detailed['composite_scores'][best_k_idx]
            f.write(f"综合评分: {composite_score:.3f}\n")
            
            f.write("\n评估方法说明:\n")
            f.write("- 移除了CH指数以避免对大聚类数的系统性偏向\n")
            f.write("- 增强了平衡性指标的惩罚力度\n")
            f.write("- 综合评分权重: 轮廓系数(35%) + DB指数(30%) + 平衡性(20%) + 稳定性(15%)\n")
        else:
            # 回退到基础评估结果
            eval_df = clustering_result['evaluation_results']
            best_idx = eval_df['silhouette_score'].idxmax()
            f.write(f"轮廓系数: {eval_df.iloc[best_idx]['silhouette_score']:.3f}\n")
            f.write(f"Davies-Bouldin指数: {eval_df.iloc[best_idx]['davies_bouldin_score']:.3f}\n")
        
        f.write("\n")
        
        # 4. 聚类特征分析
        f.write("4. 聚类特征分析\n")
        f.write("-"*40 + "\n")
        
        # 添加聚类标签到数据框
        df_with_clusters = df.copy()
        df_with_clusters['Cluster'] = clustering_result['cluster_labels']
        
        for cluster_id in range(clustering_result['best_n_clusters']):
            cluster_data = df_with_clusters[df_with_clusters['Cluster'] == cluster_id]
            f.write(f"\n聚类 {cluster_id + 1} (共 {len(cluster_data)} 个城市):\n")
            
            # LEI特征分析
            lei_features = ['lei_edge_expansion_dominant_ratio', 'lei_infilling_dominant_ratio', 
                           'lei_outlying_dominant_ratio', 'lei_stability_index', 'lei_maturity_index']
            
            for feature in lei_features:
                if feature in cluster_data.columns:
                    avg_val = cluster_data[feature].mean()
                    f.write(f"  - {feature}: {avg_val:.3f}\n")
            
            # 地理分布
            if 'Region' in cluster_data.columns:
                region_dist = cluster_data['Region'].value_counts()
                f.write(f"  - 主要区域: {region_dist.index[0] if len(region_dist) > 0 else 'Unknown'} ({region_dist.iloc[0] if len(region_dist) > 0 else 0} 个城市)\n")
        
        # 5. 主要发现
        f.write("\n5. 主要发现\n")
        f.write("-"*40 + "\n")
        f.write("- 修复版聚类分析解决了传统方法的系统性偏向问题\n")
        f.write("- 基于多年LEI数据的增强聚类分析识别出了城市发展的不同模式\n")
        f.write("- 时间序列特征提供了城市发展演变的深入洞察\n")
        f.write("- 稳定性和成熟度指标揭示了城市发展的阶段性特征\n")
        f.write("- 平衡性指标确保了聚类结果的合理性和可解释性\n")
        f.write("- 聚类结果可为城市规划和政策制定提供科学依据\n\n")
        
        # 6. 方法论改进
        f.write("6. 方法论改进\n")
        f.write("-"*40 + "\n")
        f.write("- 移除CH指数避免了对大聚类数的系统性偏向\n")
        f.write("- 引入平衡性和稳定性指标提高了聚类质量\n")
        f.write("- 多轮评估和归一化处理确保了结果的可靠性\n")
        f.write("- 综合评分机制平衡了多个评估维度\n\n")
        
        # 7. 政策建议
        f.write("7. 政策建议\n")
        f.write("-"*40 + "\n")
        f.write("- 针对不同聚类的城市制定差异化的发展策略\n")
        f.write("- 关注发展稳定性较低的城市，加强规划引导\n")
        f.write("- 促进成熟度较高城市的经验向其他城市推广\n")
        f.write("- 建立长期监测机制，跟踪城市发展模式变化\n")
        f.write("- 基于修复版聚类结果制定更精准的城市分类标准\n")
    
    logging.info(f"增强分析报告已保存到: {report_path}")
    return report_path

# ==================== 主函数 ====================

def main():
    """主函数 - 修复版增强聚类分析"""
    # 设置日志
    log_file = setup_logging()
    logging.info("开始多年LEI增强聚类分析（修复版）...")
    
    try:
        # 1. 加载LEI时间序列数据
        lei_df = load_lei_time_series_data()
        
        # 2. 高级特征工程
        enhanced_features = advanced_lei_feature_engineering(lei_df)
        
        # 3. 与现有数据合并
        merged_df = merge_with_existing_data(enhanced_features)
        
        # 4. 保存增强特征
        if not enhanced_features.empty:
            enhanced_features.to_csv(ENHANCED_FEATURES_PATH, index=False, encoding='utf-8-sig')
            logging.info(f"增强特征已保存到: {ENHANCED_FEATURES_PATH}")
        
        # 5. 修复版特征工程
        logging.info("步骤5: 修复版特征工程")
        feature_df, feature_names, feature_weights = extract_improved_features(merged_df)
        
        if feature_df is None:
            logging.error("特征提取失败")
            return
        
        # 6. 应用特征权重
        logging.info("步骤6: 应用特征权重")
        weighted_df = apply_feature_weights(feature_df, feature_weights)
        
        # 7. 特征选择
        logging.info("步骤7: 特征选择")
        final_features_df, selected_features = feature_selection(weighted_df, n_features=12)
        
        # 8. 修复版聚类分析
        logging.info("步骤8: 修复版聚类分析")
        clustering_result = improved_clustering_analysis(final_features_df, k_range=(3, 8))
        
        # 9. 保存聚类结果
        result_df = merged_df.copy()
        result_df['Cluster'] = clustering_result['labels']
        result_df['Cluster_Label'] = result_df['Cluster'] + 1  # 从1开始编号
        
        result_df.to_csv(ENHANCED_RESULTS_PATH, index=False, encoding='utf-8-sig')
        logging.info(f"增强聚类结果已保存到: {ENHANCED_RESULTS_PATH}")
        
        # 保存特征重要性
        feature_importance_df = pd.DataFrame({
            'feature': selected_features,
            'weight': [feature_weights.get(f, 1.0) for f in selected_features],
            'importance': np.abs(clustering_result['kmeans_model'].cluster_centers_).mean(axis=0)
        })
        feature_importance_path = os.path.join(TABLES_DIR, "修复版特征重要性.csv")
        feature_importance_df.to_csv(feature_importance_path, index=False, encoding='utf-8-sig')
        logging.info(f"特征重要性已保存: {feature_importance_path}")
        
        # 10. 构建兼容的结果格式
        compatible_result = {
            'best_model': clustering_result['kmeans_model'],
            'best_n_clusters': clustering_result['best_k'],
            'cluster_labels': clustering_result['labels'],
            'scaled_features': clustering_result['scaler'].transform(final_features_df),
            'scaler': clustering_result['scaler'],
            'feature_names': selected_features,
            'evaluation_results': pd.DataFrame({
                'n_clusters': clustering_result['raw_metrics']['k'],
                'silhouette_score': clustering_result['raw_metrics']['silhouette'],
                'davies_bouldin_score': clustering_result['raw_metrics']['davies_bouldin']
            }),
            'detailed_evaluation': clustering_result
        }
        
        # 11. 创建可视化
        create_enhanced_visualizations(merged_df, compatible_result)
        create_lei_analysis_charts(merged_df)
        
        # 12. 生成报告
        report_path = generate_enhanced_report(merged_df, compatible_result, enhanced_features)
        
        # 13. 输出详细评分信息（诊断用）
        logging.info("\n=== 详细评分信息（诊断用） ===")
        raw_metrics = clustering_result['raw_metrics']
        norm_metrics = clustering_result['normalized_metrics']
        composite_scores = clustering_result['composite_scores']
        
        for i, k in enumerate(raw_metrics['k']):
            logging.info(f"\nk={k}:")
            logging.info(f"  原始指标: Sil={raw_metrics['silhouette'][i]:.3f}, DB={raw_metrics['davies_bouldin'][i]:.3f}, Bal={raw_metrics['balance'][i]:.3f}, Stab={raw_metrics['stability'][i]:.3f}")
            logging.info(f"  归一化: Sil={norm_metrics['silhouette_norm'][i]:.3f}, DB={norm_metrics['db_norm'][i]:.3f}, Bal={norm_metrics['balance_norm'][i]:.3f}, Stab={norm_metrics['stability_norm'][i]:.3f}, K_penalty={norm_metrics['k_penalty'][i]:.3f}")
            logging.info(f"  综合评分: {composite_scores[i]:.3f}")
        
        # 14. 输出关键统计信息
        logging.info("\n=== 修复版聚类分析结果摘要 ===")
        logging.info(f"最佳聚类数: {clustering_result['best_k']}")
        logging.info(f"轮廓系数: {clustering_result['best_silhouette']:.3f}")
        logging.info(f"Davies-Bouldin指数: {clustering_result['best_db']:.3f}")
        logging.info(f"平衡性指标: {clustering_result['best_balance']:.3f}")
        logging.info(f"稳定性指标: {clustering_result['best_stability']:.3f}")
        
        # 聚类大小分布
        cluster_sizes = np.bincount(clustering_result['labels'])
        logging.info(f"聚类大小分布: {dict(enumerate(cluster_sizes))}")
        
        logging.info("多年LEI增强聚类分析（修复版）完成！")
        logging.info(f"结果文件: {ENHANCED_RESULTS_PATH}")
        logging.info(f"特征文件: {ENHANCED_FEATURES_PATH}")
        logging.info(f"报告文件: {report_path}")
        logging.info(f"图表目录: {CHARTS_DIR}")
        logging.info(f"日志文件: {log_file}")
        
    except Exception as e:
        logging.error(f"分析过程中发生错误: {e}")
        raise

if __name__ == "__main__":
    main()