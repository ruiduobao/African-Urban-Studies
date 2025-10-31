# -*- coding: utf-8 -*-
"""
目的：基于多维度特征对非洲城市发展进行聚类分析
功能：
1. 整合不透水面像素、扩张强度、基尼系数、division_index、LEI等多个特征
2. 使用多种聚类算法进行城市发展模式分类
3. 特征工程：时间序列特征提取、标准化处理
4. 聚类效果评估和可视化分析
5. 生成详细的聚类报告

聚类维度：
- 时间维度：扩张强度、基尼系数（时间集中度）
- 空间维度：division_index（空间分离度）、LEI（景观扩张指数）
- 规模维度：不透水面总量、扩张总量
- 模式维度：扩张类型占比、发展阶段

输入数据：
- imperv_pixels_stats_with_gini_coefficient.csv（不透水面统计+基尼系数）
- 城市不透水面分离度指数统计结果_1990.csv（division_index）
- LEI相关统计结果

输出数据：
- 城市聚类结果.csv
- 聚类可视化图表
- 聚类分析报告

作者：锐多宝 (ruiduobao)
日期：2025-07-17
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
from sklearn.preprocessing import StandardScaler, MinMaxScaler
from sklearn.decomposition import PCA
from sklearn.metrics import silhouette_score, calinski_harabasz_score, davies_bouldin_score
from sklearn.manifold import TSNE
import warnings
warnings.filterwarnings('ignore')

# ==================== 配置参数 ====================

# 输入文件路径配置
INPUT_DATA_DIR = r"F:\BaiduSyncdisk\论文\非洲城市发展和驱动力分析\代码\基于GISA不透水面分析_2025.07.16\3.聚类\输入数据"
INPUT_FILES = {
    'gini_data': r"F:\BaiduSyncdisk\论文\非洲城市发展和驱动力分析\数据\处理结果\GASA_新的统计_2025.07.16\城市不透水面统计结果\imperv_pixels_stats_with_gini_coefficient.csv",
    'landscape_data': os.path.join(INPUT_DATA_DIR, "城市不透水面分离度指数统计结果_1990.csv"),
    'lei_data': os.path.join(INPUT_DATA_DIR, "LEI统计结果_完整信息.csv"),
    # 可以根据实际情况添加更多数据源
}

# 输出文件路径配置
OUTPUT_DIR = r"f:\BaiduSyncdisk\论文\非洲城市发展和驱动力分析\代码\基于GISA不透水面分析_2025.07.16\3.聚类"
OUTPUT_CSV_PATH = os.path.join(OUTPUT_DIR, "城市聚类结果.csv")
PREPROCESSED_DATA_PATH = os.path.join(OUTPUT_DIR, "预处理合并数据.csv")
LOG_DIR = os.path.join(OUTPUT_DIR, "logs")
CHART_DIR = os.path.join(OUTPUT_DIR, "charts")

# 聚类参数配置
CLUSTERING_CONFIG = {
    'kmeans_clusters': [3, 4, 5, 6, 7, 8],  # K-means聚类数范围
    'random_state': 42                       # 随机种子
}

# 年份列表（根据GISA数据）
YEAR_LIST = [1972, 1978, 1985, 1986, 1987, 1988, 1989, 1990, 1991, 1992, 1993, 1994, 1995, 1996, 1997, 1998, 1999, 2000, 2001, 2002, 2003, 2004, 2005, 2006, 2007, 2008, 2009, 2010, 2011, 2012, 2013, 2014, 2015, 2016, 2017, 2018, 2019, 2020]

# ==================== 日志配置 ====================

def setup_logging():
    """
    设置日志记录系统
    
    返回:
        str: 日志文件路径
    """
    # 创建日志目录
    os.makedirs(LOG_DIR, exist_ok=True)
    
    # 设置日志文件名（包含时间戳）
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    log_file = os.path.join(LOG_DIR, f"city_clustering_{timestamp}.log")
    
    # 配置日志格式
    logging.basicConfig(
        level=logging.INFO,
        format='%(asctime)s - %(levelname)s - %(message)s',
        handlers=[
            logging.FileHandler(log_file, encoding='utf-8'),
            logging.StreamHandler(sys.stdout)
        ]
    )
    
    return log_file

# ==================== 数据加载和预处理 ====================

def process_lei_time_series(lei_df):
    """
    处理LEI时间序列数据，提取每个城市的LEI发展模式特征
    
    参数:
        lei_df (pd.DataFrame): LEI原始数据
    
    返回:
        pd.DataFrame: 每个城市的LEI时间序列特征
    """
    logging.info("处理LEI时间序列数据...")
    
    lei_features_list = []
    
    for city_id in lei_df['city_id'].unique():
        city_lei = lei_df[lei_df['city_id'] == city_id].copy()
        city_lei = city_lei.sort_values('period')
        
        # 基本信息
        features = {
            'city_id': city_id,
            'COUNTRY_ISO': city_lei['COUNTRY_ISO'].iloc[0] if 'COUNTRY_ISO' in city_lei.columns else None,
            'COUNTRY': city_lei['COUNTRY'].iloc[0] if 'COUNTRY' in city_lei.columns else None,
            'Region': city_lei['Region'].iloc[0] if 'Region' in city_lei.columns else None,
        }
        
        # 1. 主导扩张类型（出现频率最高的类型）
        growth_type_counts = city_lei['growth_type'].value_counts()
        features['lei_dominant_type'] = growth_type_counts.index[0] if len(growth_type_counts) > 0 else 'Unknown'
        features['lei_dominant_ratio'] = growth_type_counts.iloc[0] / len(city_lei) if len(growth_type_counts) > 0 else 0
        
        # 2. 扩张类型多样性（香农多样性指数）
        type_probs = growth_type_counts / len(city_lei)
        features['lei_diversity'] = -np.sum(type_probs * np.log(type_probs + 1e-8))
        
        # 3. 各类型占比
        for growth_type in ['Edge-expansion Dominant', 'Infilling Dominant', 'Outlying Dominant']:
            type_ratio = (city_lei['growth_type'] == growth_type).sum() / len(city_lei)
            safe_name = growth_type.replace('-', '_').replace(' ', '_').lower()
            features[f'lei_{safe_name}_ratio'] = type_ratio
        
        # 4. 时间序列特征
        features['lei_periods_count'] = len(city_lei)  # 有数据的时期数
        
        # 5. 扩张模式转换特征
        if len(city_lei) > 1:
            # 计算模式转换次数
            transitions = 0
            for i in range(1, len(city_lei)):
                if city_lei.iloc[i]['growth_type'] != city_lei.iloc[i-1]['growth_type']:
                    transitions += 1
            features['lei_transitions'] = transitions
            features['lei_stability'] = 1 - (transitions / (len(city_lei) - 1))  # 稳定性指数
            
            # 早期和晚期主导类型
            early_periods = city_lei.iloc[:len(city_lei)//2]
            late_periods = city_lei.iloc[len(city_lei)//2:]
            
            features['lei_early_dominant'] = early_periods['growth_type'].mode().iloc[0] if len(early_periods) > 0 else 'Unknown'
            features['lei_late_dominant'] = late_periods['growth_type'].mode().iloc[0] if len(late_periods) > 0 else 'Unknown'
            
            # 发展趋势（从边缘扩张到填充的趋势）
            edge_trend = 0
            infill_trend = 0
            for i, row in city_lei.iterrows():
                weight = (i + 1) / len(city_lei)  # 时间权重
                if row['growth_type'] == 'Edge-expansion Dominant':
                    edge_trend += weight
                elif row['growth_type'] == 'Infilling Dominant':
                    infill_trend += weight
            
            features['lei_edge_trend'] = edge_trend
            features['lei_infill_trend'] = infill_trend
            features['lei_maturity_trend'] = infill_trend - edge_trend  # 成熟度趋势
        else:
            features['lei_transitions'] = 0
            features['lei_stability'] = 1.0
            features['lei_early_dominant'] = features['lei_dominant_type']
            features['lei_late_dominant'] = features['lei_dominant_type']
            features['lei_edge_trend'] = 0
            features['lei_infill_trend'] = 0
            features['lei_maturity_trend'] = 0
        
        lei_features_list.append(features)
    
    lei_features_df = pd.DataFrame(lei_features_list)
    logging.info(f"LEI时间序列特征处理完成，生成 {len(lei_features_df)} 个城市的特征")
    
    return lei_features_df

def load_and_merge_data():
    """
    加载并合并多个数据源
    
    返回:
        pd.DataFrame: 合并后的数据框
    """
    logging.info("开始加载和合并数据...")
    
    # 主数据框（基尼系数数据）
    main_df = None
    
    # 尝试加载基尼系数数据
    try:
        if os.path.exists(INPUT_FILES['gini_data']):
            main_df = pd.read_csv(INPUT_FILES['gini_data'])
            logging.info(f"成功加载基尼系数数据: {len(main_df)} 个城市")
        else:
            logging.warning(f"基尼系数数据文件不存在: {INPUT_FILES['gini_data']}")
    except Exception as e:
        logging.error(f"加载基尼系数数据失败: {e}")
    
    # 尝试加载景观指数数据（division_index等）
    try:
        if os.path.exists(INPUT_FILES['landscape_data']):
            landscape_df = pd.read_csv(INPUT_FILES['landscape_data'])
            logging.info(f"成功加载景观指数数据: {len(landscape_df)} 个城市")
            
            # 如果主数据框存在，则合并
            if main_df is not None:
                # 基于city_index合并（根据示例数据）
                if 'city_index' in landscape_df.columns:
                    # 为主数据框添加索引列用于合并
                    main_df['city_index'] = main_df.index
                    main_df = pd.merge(main_df, landscape_df[['city_index', 'division_index', 'urban_pattern', 'num_patches', 'largest_patch_ratio', 'patch_density_per_km2', 'impervious_ratio', 'impervious_area_km2']], 
                                     on='city_index', how='left', suffixes=('', '_landscape'))
                    logging.info("成功合并景观指数数据")
                else:
                    logging.warning("景观指数数据中缺少city_index列，无法合并")
            else:
                main_df = landscape_df
        else:
            logging.warning(f"景观指数数据文件不存在: {INPUT_FILES['landscape_data']}")
    except Exception as e:
        logging.error(f"加载景观指数数据失败: {e}")
    
    # 尝试加载LEI数据
    try:
        if os.path.exists(INPUT_FILES['lei_data']):
            lei_df = pd.read_csv(INPUT_FILES['lei_data'])
            logging.info(f"成功加载LEI数据: {len(lei_df)} 条记录")
            
            # 处理LEI数据：保留所有时间段的数据进行时间序列分析
            if 'city_id' in lei_df.columns and 'growth_type' in lei_df.columns and 'period' in lei_df.columns:
                # 计算每个城市的LEI时间序列特征
                lei_features = process_lei_time_series(lei_df)
                
                # 如果主数据框存在，则合并
                if main_df is not None:
                    # 为主数据框添加city_id列（假设与city_index对应）
                    if 'city_index' in main_df.columns:
                        main_df['city_id'] = main_df['city_index'] + 1  # 假设city_id从1开始
                        main_df = pd.merge(main_df, lei_features, 
                                         on='city_id', how='left', suffixes=('', '_lei'))
                        logging.info(f"成功合并LEI时间序列特征，匹配到 {main_df['lei_dominant_type'].notna().sum()} 个城市的LEI信息")
                    else:
                        logging.warning("主数据框中缺少city_index列，无法合并LEI数据")
                else:
                    main_df = lei_features
            else:
                logging.warning("LEI数据中缺少必要的列（city_id, growth_type, period），无法合并")
        else:
            logging.warning(f"LEI数据文件不存在: {INPUT_FILES['lei_data']}")
    except Exception as e:
        logging.error(f"加载LEI数据失败: {e}")
    
    # 如果没有加载到任何数据，创建模拟数据
    if main_df is None:
        logging.warning("未能加载任何实际数据，创建模拟数据进行演示...")
        main_df = create_mock_data()
    
    # 处理缺失的LEI数据
    if 'lei_dominant_type' in main_df.columns:
        missing_lei_count = main_df['lei_dominant_type'].isna().sum()
        if missing_lei_count > 0:
            logging.info(f"有 {missing_lei_count} 个城市缺少LEI数据，将填充为默认值")
            # 填充LEI相关的缺失值
            main_df['lei_dominant_type'] = main_df['lei_dominant_type'].fillna('Unknown')
            main_df['lei_diversity'] = main_df['lei_diversity'].fillna(0)
            main_df['lei_stability'] = main_df['lei_stability'].fillna(1)
            main_df['lei_dominant_ratio'] = main_df['lei_dominant_ratio'].fillna(0)
            main_df['lei_transitions'] = main_df['lei_transitions'].fillna(0)
            main_df['lei_periods_count'] = main_df['lei_periods_count'].fillna(0)
            main_df['lei_maturity_trend'] = main_df['lei_maturity_trend'].fillna(0)
            main_df['lei_edge_trend'] = main_df['lei_edge_trend'].fillna(0)
            main_df['lei_infill_trend'] = main_df['lei_infill_trend'].fillna(0)
            main_df['lei_early_dominant'] = main_df['lei_early_dominant'].fillna('Unknown')
            main_df['lei_late_dominant'] = main_df['lei_late_dominant'].fillna('Unknown')
            
            # 填充各类型占比
            lei_ratio_cols = ['lei_edge_expansion_dominant_ratio', 'lei_infilling_dominant_ratio', 'lei_outlying_dominant_ratio']
            for col in lei_ratio_cols:
                if col in main_df.columns:
                    main_df[col] = main_df[col].fillna(0)
    
    logging.info(f"数据合并完成，最终数据维度: {main_df.shape}")
    return main_df

def create_mock_data(n_cities=1000):
    """
    创建基于真实数据分布的模拟数据
    
    参数:
        n_cities (int): 模拟城市数量
    
    返回:
        pd.DataFrame: 模拟数据框
    """
    logging.info(f"创建 {n_cities} 个城市的模拟数据...")
    
    np.random.seed(42)
    
    # 基于真实数据分布生成模拟数据，而非预设类型
    data = []
    for i in range(n_cities):
        # 使用多元正态分布生成相关特征
        # 扩张强度：对数正态分布，范围0.1-20
        expansion_intensity = np.random.lognormal(mean=1.5, sigma=1.0)
        expansion_intensity = np.clip(expansion_intensity, 0.1, 20)
        
        # 基尼系数：Beta分布，偏向中等值
        gini_coefficient = np.random.beta(2, 3)  # 偏向0.4左右
        
        # 分离度指数：与基尼系数负相关
        division_index = np.random.beta(2, 2) * (1 - gini_coefficient * 0.5) + np.random.normal(0, 0.1)
        division_index = np.clip(division_index, 0, 1)
        
        # 总扩张量：与扩张强度正相关
        total_expansion = expansion_intensity * np.random.lognormal(mean=8, sigma=1)
        total_expansion = np.clip(total_expansion, 1000, 200000)
        
        # 其他特征基于主要特征生成
        max_annual_expansion = total_expansion * np.random.uniform(0.05, 0.4)
        avg_annual_expansion = total_expansion / np.random.randint(20, 48)
        expansion_years = int(total_expansion / avg_annual_expansion)
        
        # 空间特征
        num_patches = int(np.random.lognormal(mean=2, sigma=1))
        num_patches = np.clip(num_patches, 1, 150)
        
        largest_patch_ratio = np.random.beta(3, 2)  # 偏向较大值
        patch_density_per_km2 = np.random.gamma(2, 2)  # Gamma分布
        
        data.append({
            'City_ID': f'City_{i+1:04d}',
            'City_Name': f'城市_{i+1}',
            'Expansion_Intensity_Avg': expansion_intensity,
            'Gini_Coefficient': gini_coefficient,
            'division_index': division_index,
            'Total_Expansion': total_expansion,
            'Max_Annual_Expansion': max_annual_expansion,
            'Avg_Annual_Expansion': avg_annual_expansion,
            'Expansion_Years': expansion_years,
            'num_patches': num_patches,
            'largest_patch_ratio': largest_patch_ratio,
            'patch_density_per_km2': patch_density_per_km2
        })
    
    return pd.DataFrame(data)

def extract_features(df):
    """
    特征工程：提取和构造聚类特征
    
    参数:
        df (pd.DataFrame): 原始数据框
    
    返回:
        tuple: (特征数据框, 特征名称列表)
    """
    logging.info("开始特征工程...")
    
    features = []
    feature_names = []
    
    # 1. 时间维度特征
    if 'Gini_Coefficient' in df.columns:
        features.append(df['Gini_Coefficient'].fillna(0))
        feature_names.append('时间集中度(基尼系数)')
    
    if 'Expansion_Intensity_Avg' in df.columns:
        features.append(df['Expansion_Intensity_Avg'].fillna(0))
        feature_names.append('平均扩张强度')
    
    # 2. 空间维度特征
    if 'division_index' in df.columns:
        features.append(df['division_index'].fillna(0))
        feature_names.append('空间分离度')
    
    if 'largest_patch_ratio' in df.columns:
        features.append(df['largest_patch_ratio'].fillna(0))
        feature_names.append('最大斑块比例')
    
    if 'patch_density_per_km2' in df.columns:
        features.append(np.log1p(df['patch_density_per_km2'].fillna(0)))
        feature_names.append('斑块密度(对数)')
    
    # 3. 规模维度特征
    if 'Total_Expansion' in df.columns:
        features.append(np.log1p(df['Total_Expansion'].fillna(0)))
        feature_names.append('总扩张量(对数)')
    
    if 'Max_Annual_Expansion' in df.columns:
        features.append(np.log1p(df['Max_Annual_Expansion'].fillna(0)))
        feature_names.append('最大年度扩张量(对数)')
    
    # 4. 发展模式特征
    if 'Expansion_Years' in df.columns:
        features.append(df['Expansion_Years'].fillna(0))
        feature_names.append('扩张年数')
    
    if 'num_patches' in df.columns:
        features.append(np.log1p(df['num_patches'].fillna(0)))
        feature_names.append('斑块数量(对数)')
    
    # 5. LEI时间序列特征（景观扩张指数）
    # 主导扩张类型特征
    if 'lei_dominant_type' in df.columns:
        lei_mapping = {
            'Edge-expansion Dominant': 1,  # 边缘扩张主导
            'Infilling Dominant': 2,      # 填充主导
            'Outlying Dominant': 3,       # 飞地扩张主导
            'Unknown': 0                  # 未知类型
        }
        lei_numeric = df['lei_dominant_type'].map(lei_mapping).fillna(0)
        features.append(lei_numeric)
        feature_names.append('LEI主导扩张类型')
    
    # LEI多样性和稳定性特征
    if 'lei_diversity' in df.columns:
        features.append(df['lei_diversity'].fillna(0))
        feature_names.append('LEI扩张类型多样性')
    
    if 'lei_stability' in df.columns:
        features.append(df['lei_stability'].fillna(1))
        feature_names.append('LEI扩张模式稳定性')
    
    if 'lei_dominant_ratio' in df.columns:
        features.append(df['lei_dominant_ratio'].fillna(0))
        feature_names.append('LEI主导类型占比')
    
    # LEI各类型占比特征
    lei_ratio_cols = ['lei_edge_expansion_dominant_ratio', 'lei_infilling_dominant_ratio', 'lei_outlying_dominant_ratio']
    for col in lei_ratio_cols:
        if col in df.columns:
            features.append(df[col].fillna(0))
            feature_names.append(f'{col.replace("_", " ").title()}')
    
    # LEI时间序列特征
    if 'lei_transitions' in df.columns:
        features.append(df['lei_transitions'].fillna(0))
        feature_names.append('LEI模式转换次数')
    
    if 'lei_periods_count' in df.columns:
        features.append(df['lei_periods_count'].fillna(0))
        feature_names.append('LEI数据时期数')
    
    # LEI发展趋势特征
    if 'lei_maturity_trend' in df.columns:
        features.append(df['lei_maturity_trend'].fillna(0))
        feature_names.append('LEI城市成熟度趋势')
    
    if 'lei_edge_trend' in df.columns:
        features.append(df['lei_edge_trend'].fillna(0))
        feature_names.append('LEI边缘扩张趋势')
    
    if 'lei_infill_trend' in df.columns:
        features.append(df['lei_infill_trend'].fillna(0))
        feature_names.append('LEI填充扩张趋势')
    
    # LEI早期晚期对比特征
    if 'lei_early_dominant' in df.columns and 'lei_late_dominant' in df.columns:
        # 计算早期晚期模式是否一致
        consistency = (df['lei_early_dominant'] == df['lei_late_dominant']).astype(int)
        features.append(consistency.fillna(0))
        feature_names.append('LEI早晚期模式一致性')
    
    # 6. 不透水面比例特征
    if 'impervious_ratio' in df.columns:
        features.append(df['impervious_ratio'].fillna(0))
        feature_names.append('不透水面比例')
    
    if 'impervious_area_km2' in df.columns:
        features.append(np.log1p(df['impervious_area_km2'].fillna(0)))
        feature_names.append('不透水面面积(对数)')
    
    # 7. 构造复合特征
    if 'Total_Expansion' in df.columns and 'Expansion_Years' in df.columns:
        expansion_efficiency = df['Total_Expansion'] / (df['Expansion_Years'] + 1)
        features.append(np.log1p(expansion_efficiency.fillna(0)))
        feature_names.append('扩张效率(对数)')
    
    if 'Gini_Coefficient' in df.columns and 'division_index' in df.columns:
        spatial_temporal_index = df['Gini_Coefficient'] * df['division_index']
        features.append(spatial_temporal_index.fillna(0))
        feature_names.append('时空复合指数')
    
    # 空间紧凑度指数（结合多个空间特征）
    if 'division_index' in df.columns and 'largest_patch_ratio' in df.columns:
        spatial_compactness = (1 - df['division_index']) * df['largest_patch_ratio']
        features.append(spatial_compactness.fillna(0))
        feature_names.append('空间紧凑度指数')
    
    # 转换为DataFrame
    if features:
        feature_df = pd.DataFrame(np.column_stack(features), columns=feature_names)
        logging.info(f"特征工程完成，提取 {len(feature_names)} 个特征")
        return feature_df, feature_names
    else:
        logging.error("未能提取任何有效特征")
        return pd.DataFrame(), []

# ==================== 聚类算法原理和实现 ====================

"""
聚类算法原理说明：

1. K-means算法原理：
   K-means是一种基于距离的聚类算法，通过迭代优化目标函数来寻找最优聚类中心。
   
   算法步骤：
   (1) 随机初始化k个聚类中心 μ₁, μ₂, ..., μₖ
   (2) 分配步骤：将每个数据点分配到最近的聚类中心
       c⁽ⁱ⁾ = argmin_j ||x⁽ⁱ⁾ - μⱼ||²
   (3) 更新步骤：重新计算每个聚类的中心
       μⱼ = (1/|Cⱼ|) Σ_{x∈Cⱼ} x
   (4) 重复步骤(2)和(3)直到收敛
   
   目标函数：J = Σᵢ₌₁ⁿ ||x⁽ⁱ⁾ - μ_{c⁽ⁱ⁾}||²
   其中 x⁽ⁱ⁾ 是第i个数据点，μ_{c⁽ⁱ⁾} 是其所属聚类的中心

2. DBSCAN算法原理：
   DBSCAN是一种基于密度的聚类算法，能够发现任意形状的聚类并识别噪声点。
   
   核心概念：
   - ε-邻域：N_ε(p) = {q ∈ D | dist(p,q) ≤ ε}
   - 核心点：|N_ε(p)| ≥ MinPts
   - 边界点：不是核心点但在某个核心点的ε-邻域内
   - 噪声点：既不是核心点也不是边界点
   
   算法步骤：
   (1) 对每个未访问的点p，检查其ε-邻域
   (2) 如果p是核心点，创建新聚类并递归添加密度可达的点
   (3) 如果p不是核心点且不属于任何聚类，标记为噪声点

3. 层次聚类算法原理：
   层次聚类通过构建聚类树（树状图）来组织数据。
   
   凝聚层次聚类步骤：
   (1) 初始化：每个数据点作为一个聚类
   (2) 计算所有聚类对之间的距离
   (3) 合并距离最近的两个聚类
   (4) 重复步骤(2)和(3)直到达到期望的聚类数
   
   链接准则：
   - 单链接：min{d(x,y) : x∈Cᵢ, y∈Cⱼ}
   - 完全链接：max{d(x,y) : x∈Cᵢ, y∈Cⱼ}
   - 平均链接：(1/|Cᵢ||Cⱼ|) Σ_{x∈Cᵢ,y∈Cⱼ} d(x,y)
   - Ward链接：最小化合并后的方差增加

4. 聚类评价指标：
   
   (1) 轮廓系数 (Silhouette Coefficient)：
       s(i) = (b(i) - a(i)) / max{a(i), b(i)}
       其中：
       - a(i) = 平均类内距离
       - b(i) = 平均最近类间距离
       取值范围：[-1, 1]，值越大表示聚类效果越好
   
   (2) Calinski-Harabasz指数 (CH指数)：
       CH = (SSB/(k-1)) / (SSW/(n-k))
       其中：
       - SSB = 类间平方和
       - SSW = 类内平方和
       - k = 聚类数，n = 样本数
       值越大表示聚类效果越好
   
   (3) Davies-Bouldin指数 (DB指数)：
       DB = (1/k) Σᵢ₌₁ᵏ max_{j≠i} {(σᵢ + σⱼ)/d(cᵢ,cⱼ)}
       其中：
       - σᵢ = 聚类i内的平均距离
       - d(cᵢ,cⱼ) = 聚类中心i和j之间的距离
       值越小表示聚类效果越好
   
   (4) 平衡性指标：
       Balance = max(|Cᵢ|) / min(|Cⱼ|)
       其中 |Cᵢ| 表示聚类i的大小
       值越接近1表示聚类越平衡

5. 综合评分计算：
   本研究采用加权综合评分方法：
   Score = 0.4 × S_norm + 0.2 × CH_norm + 0.2 × (1-DB_norm) + 0.2 × Balance_norm
   
   其中各指标标准化方法：
   - S_norm = (S - S_min) / (S_max - S_min)
   - CH_norm = (log(CH) - log(CH_min)) / (log(CH_max) - log(CH_min))
   - DB_norm = (DB - DB_min) / (DB_max - DB_min)
   - Balance_norm = (1/Balance - 1/Balance_max) / (1/Balance_min - 1/Balance_max)
"""

def find_optimal_clustering_config(X, feature_names):
    """
    自动寻找最优聚类配置（算法+聚类数+评估指标）
    
    参数:
        X (np.array): 标准化后的特征矩阵
        feature_names (list): 特征名称列表
    
    返回:
        tuple: (最优聚类结果, 最优配置, 所有评估结果)
    """
    logging.info("自动寻找最优聚类配置...")
    
    # 定义聚类方法
    clustering_methods = {
        'kmeans': lambda n: KMeans(n_clusters=n, random_state=CLUSTERING_CONFIG['random_state'], n_init=10),
        'hierarchical': lambda n: AgglomerativeClustering(n_clusters=n),
        'gaussian_mixture': lambda n: GaussianMixture(n_components=n, random_state=CLUSTERING_CONFIG['random_state'])
    }
    
    # 测试聚类数范围
    n_clusters_range = range(3, 9)  # 3-8个聚类
    
    results = []
    
    for method_name, method_func in clustering_methods.items():
        for n_clusters in n_clusters_range:
            try:
                # 执行聚类
                clusterer = method_func(n_clusters)
                if method_name == 'gaussian_mixture':
                    clusterer.fit(X)
                    labels = clusterer.predict(X)
                else:
                    labels = clusterer.fit_predict(X)
                
                # 检查聚类结果有效性
                n_unique_labels = len(np.unique(labels[labels >= 0]))
                if n_unique_labels < 2:
                    continue
                
                labels = labels.astype(int)
                
                # 计算多种评估指标
                silhouette = silhouette_score(X, labels)
                calinski = calinski_harabasz_score(X, labels)
                davies_bouldin = davies_bouldin_score(X, labels)
                
                # 计算类别平衡度
                cluster_counts = np.bincount(labels[labels >= 0])
                balance_ratio = cluster_counts.max() / cluster_counts.min() if cluster_counts.min() > 0 else np.inf
                
                # 存储结果
                result = {
                    'method': method_name,
                    'n_clusters': n_clusters,
                    'silhouette': silhouette,
                    'calinski': calinski,
                    'davies_bouldin': davies_bouldin,
                    'balance_ratio': balance_ratio,
                    'labels': labels
                }
                
                results.append(result)
                
                logging.info(f"{method_name}(n={n_clusters}): 轮廓={silhouette:.3f}, CH={calinski:.1f}, DB={davies_bouldin:.3f}, 平衡={balance_ratio:.1f}")
                
            except Exception as e:
                logging.warning(f"{method_name}(n={n_clusters}) 失败: {str(e)}")
    
    if not results:
        logging.error("未找到有效的聚类结果")
        return None, None, []
    
    # 计算综合评分
    results_df = pd.DataFrame(results)
    
    # 标准化各指标
    results_df['silhouette_norm'] = (results_df['silhouette'] - results_df['silhouette'].min()) / (results_df['silhouette'].max() - results_df['silhouette'].min() + 1e-8)
    results_df['calinski_norm'] = (np.log(results_df['calinski']) - np.log(results_df['calinski']).min()) / (np.log(results_df['calinski']).max() - np.log(results_df['calinski']).min() + 1e-8)
    results_df['davies_bouldin_norm'] = 1 - (results_df['davies_bouldin'] - results_df['davies_bouldin'].min()) / (results_df['davies_bouldin'].max() - results_df['davies_bouldin'].min() + 1e-8)
    results_df['balance_norm'] = 1 / (results_df['balance_ratio'] + 1e-8)
    results_df['balance_norm'] = (results_df['balance_norm'] - results_df['balance_norm'].min()) / (results_df['balance_norm'].max() - results_df['balance_norm'].min() + 1e-8)
    
    # 综合评分（加权平均）
    results_df['composite_score'] = (
        results_df['silhouette_norm'] * 0.4 +
        results_df['calinski_norm'] * 0.2 +
        results_df['davies_bouldin_norm'] * 0.2 +
        results_df['balance_norm'] * 0.2
    )
    
    # 选择最佳配置
    best_config = results_df.loc[results_df['composite_score'].idxmax()]
    
    logging.info(f"\n🏆 最优聚类配置:")
    logging.info(f"   方法: {best_config['method']}")
    logging.info(f"   聚类数: {best_config['n_clusters']}")
    logging.info(f"   轮廓系数: {best_config['silhouette']:.3f}")
    logging.info(f"   综合评分: {best_config['composite_score']:.3f}")
    
    return best_config['labels'], best_config, results_df.to_dict('records')

# DBSCAN算法已移除

def perform_hierarchical_clustering(X, feature_names, n_clusters=5):
    """
    执行层次聚类
    
    参数:
        X (np.array): 标准化后的特征矩阵
        feature_names (list): 特征名称列表
        n_clusters (int): 聚类数
    
    返回:
        tuple: (聚类结果, 评估指标)
    """
    logging.info(f"执行层次聚类 (n_clusters={n_clusters})...")
    
    hierarchical = AgglomerativeClustering(n_clusters=n_clusters)
    labels = hierarchical.fit_predict(X)
    
    # 计算评估指标
    silhouette = silhouette_score(X, labels)
    calinski = calinski_harabasz_score(X, labels)
    davies_bouldin = davies_bouldin_score(X, labels)
    
    scores = {
        'silhouette': silhouette,
        'calinski_harabasz': calinski,
        'davies_bouldin': davies_bouldin
    }
    
    logging.info(f"层次聚类结果: 轮廓系数={silhouette:.3f}, CH指数={calinski:.1f}, DB指数={davies_bouldin:.3f}")
    
    return labels, scores

# ==================== 可视化函数 ====================

def create_clustering_visualizations(X, labels_dict, feature_names, df):
    """
    创建聚类可视化图表
    
    参数:
        X (np.array): 标准化后的特征矩阵
        labels_dict (dict): 不同算法的聚类结果
        feature_names (list): 特征名称列表
        df (pd.DataFrame): 原始数据框
    """
    logging.info("创建聚类可视化图表...")
    
    # 创建图表目录
    os.makedirs(CHART_DIR, exist_ok=True)
    
    # 1. PCA降维可视化
    plt.figure(figsize=(20, 12))
    
    # 执行PCA降维
    pca = PCA(n_components=2, random_state=CLUSTERING_CONFIG['random_state'])
    X_pca = pca.fit_transform(X)
    
    # 为每种聚类方法创建子图
    n_methods = len(labels_dict)
    for i, (method_name, labels) in enumerate(labels_dict.items()):
        plt.subplot(2, n_methods, i+1)
        
        if labels is not None:
            unique_labels = set(labels)
            colors = plt.cm.Set3(np.linspace(0, 1, len(unique_labels)))
            
            for label, color in zip(unique_labels, colors):
                if label == -1:  # 噪声点
                    color = 'black'
                    marker = 'x'
                    alpha = 0.5
                else:
                    marker = 'o'
                    alpha = 0.7
                
                mask = labels == label
                plt.scatter(X_pca[mask, 0], X_pca[mask, 1], 
                           c=[color], marker=marker, alpha=alpha, 
                           label=f'Cluster {label}' if label != -1 else 'Noise')
            
            plt.title(f'{method_name}\n(PCA Dimensionality Reduction)', fontsize=12)
            plt.xlabel(f'PC1 ({pca.explained_variance_ratio_[0]:.2%})')
            plt.ylabel(f'PC2 ({pca.explained_variance_ratio_[1]:.2%})')
            plt.legend(bbox_to_anchor=(1.05, 1), loc='upper left')
        else:
            plt.text(0.5, 0.5, 'No Valid Clustering Results', ha='center', va='center', transform=plt.gca().transAxes)
            plt.title(f'{method_name}\n(No Results)', fontsize=12)
    
    # 2. t-SNE降维可视化
    if X.shape[0] <= 1000:  # t-SNE对大数据集较慢
        tsne = TSNE(n_components=2, random_state=CLUSTERING_CONFIG['random_state'], perplexity=min(30, X.shape[0]-1))
        X_tsne = tsne.fit_transform(X)
        
        for i, (method_name, labels) in enumerate(labels_dict.items()):
            plt.subplot(2, n_methods, n_methods + i + 1)
            
            if labels is not None:
                unique_labels = set(labels)
                colors = plt.cm.Set3(np.linspace(0, 1, len(unique_labels)))
                
                for label, color in zip(unique_labels, colors):
                    if label == -1:  # 噪声点
                        color = 'black'
                        marker = 'x'
                        alpha = 0.5
                    else:
                        marker = 'o'
                        alpha = 0.7
                    
                    mask = labels == label
                    plt.scatter(X_tsne[mask, 0], X_tsne[mask, 1], 
                               c=[color], marker=marker, alpha=alpha, 
                               label=f'Cluster {label}' if label != -1 else 'Noise')
                
                plt.title(f'{method_name}\n(t-SNE Dimensionality Reduction)', fontsize=12)
                plt.xlabel('t-SNE 1')
                plt.ylabel('t-SNE 2')
                plt.legend(bbox_to_anchor=(1.05, 1), loc='upper left')
            else:
                plt.text(0.5, 0.5, 'No Valid Clustering Results', ha='center', va='center', transform=plt.gca().transAxes)
                plt.title(f'{method_name}\n(No Results)', fontsize=12)
    
    plt.tight_layout()
    plt.savefig(os.path.join(CHART_DIR, 'clustering_results_visualization.png'), dpi=300, bbox_inches='tight')
    plt.close()
    
    # 3. 特征重要性分析
    if 'K-means' in labels_dict and labels_dict['K-means'] is not None:
        plt.figure(figsize=(12, 8))
        
        # 计算每个特征在不同聚类中的均值
        labels = labels_dict['K-means']
        feature_importance = []
        
        for i, feature_name in enumerate(feature_names):
            cluster_means = []
            for cluster_id in set(labels):
                if cluster_id != -1:  # 排除噪声点
                    mask = labels == cluster_id
                    cluster_mean = X[mask, i].mean()
                    cluster_means.append(cluster_mean)
            
            # 计算特征的方差作为重要性指标
            if cluster_means:
                importance = np.var(cluster_means)
                feature_importance.append((feature_name, importance))
        
        # 排序并绘制
        feature_importance.sort(key=lambda x: x[1], reverse=True)
        features, importances = zip(*feature_importance)
        
        plt.barh(range(len(features)), importances)
        plt.yticks(range(len(features)), features)
        plt.xlabel('Feature Importance (Inter-cluster Variance)')
        plt.title('Feature Importance Analysis in Clustering')
        plt.tight_layout()
        plt.savefig(os.path.join(CHART_DIR, 'feature_importance_analysis.png'), dpi=300, bbox_inches='tight')
        plt.close()
    
    logging.info(f"可视化图表已保存到: {CHART_DIR}")

def create_cluster_analysis_report(df, labels_dict, feature_names):
    """
    创建聚类分析报告
    
    参数:
        df (pd.DataFrame): 原始数据框
        labels_dict (dict): 不同算法的聚类结果
        feature_names (list): 特征名称列表
    
    返回:
        dict: 聚类分析报告
    """
    logging.info("生成聚类分析报告...")
    
    report = {
        'summary': {
            'total_cities': len(df),
            'features_used': feature_names,
            'clustering_methods': list(labels_dict.keys())
        },
        'cluster_analysis': {}
    }
    
    # 分析每种聚类方法的结果
    for method_name, labels in labels_dict.items():
        if labels is not None:
            unique_labels = set(labels)
            n_clusters = len(unique_labels) - (1 if -1 in unique_labels else 0)
            n_noise = list(labels).count(-1) if -1 in labels else 0
            
            cluster_info = {
                'n_clusters': n_clusters,
                'n_noise': n_noise,
                'cluster_sizes': {},
                'cluster_characteristics': {}
            }
            
            # 分析每个聚类的特征
            for cluster_id in unique_labels:
                if cluster_id != -1:  # 排除噪声点
                    mask = labels == cluster_id
                    cluster_data = df[mask]
                    cluster_size = np.sum(mask)
                    
                    cluster_info['cluster_sizes'][f'聚类_{cluster_id}'] = cluster_size
                    
                    # 计算聚类特征统计
                    characteristics = {}
                    for feature in feature_names:
                        if feature in df.columns:
                            feature_values = cluster_data[feature].dropna()
                            if len(feature_values) > 0:
                                characteristics[feature] = {
                                    'mean': float(feature_values.mean()),
                                    'std': float(feature_values.std()),
                                    'min': float(feature_values.min()),
                                    'max': float(feature_values.max())
                                }
                    
                    cluster_info['cluster_characteristics'][f'聚类_{cluster_id}'] = characteristics
            
            report['cluster_analysis'][method_name] = cluster_info
        else:
            report['cluster_analysis'][method_name] = {'error': '无有效聚类结果'}
    
    return report

# ==================== 主处理函数 ====================

def main():
    """
    主函数：执行城市发展聚类分析
    """
    # 设置日志
    log_file = setup_logging()
    logging.info("="*80)
    logging.info("非洲城市发展聚类分析")
    logging.info("="*80)
    logging.info(f"日志文件: {log_file}")
    
    # 创建输出目录
    os.makedirs(OUTPUT_DIR, exist_ok=True)
    os.makedirs(CHART_DIR, exist_ok=True)
    
    try:
        # 1. 数据加载和预处理
        logging.info("步骤1: 数据加载和预处理...")
        df = load_and_merge_data()
        
        if df.empty:
            logging.error("未能加载任何数据，程序终止")
            return
        
        # 1.5. 保存预处理合并数据
        logging.info("步骤1.5: 保存预处理合并数据...")
        df.to_csv(PREPROCESSED_DATA_PATH, index=False, encoding='utf-8-sig')
        logging.info(f"预处理合并数据已保存到: {PREPROCESSED_DATA_PATH}")
        logging.info(f"合并数据包含 {len(df)} 个城市，{len(df.columns)} 个字段")
        
        # 显示数据概览
        logging.info("\n数据概览:")
        logging.info(f"数据维度: {df.shape}")
        logging.info(f"主要字段: {list(df.columns[:10])}{'...' if len(df.columns) > 10 else ''}")
        
        # 检查关键字段的数据完整性
        key_fields = ['division_index', 'growth_type', 'gini_coef', 'impervious_ratio']
        for field in key_fields:
            if field in df.columns:
                missing_count = df[field].isna().sum()
                missing_pct = missing_count / len(df) * 100
                logging.info(f"{field}: {len(df) - missing_count}/{len(df)} 有效 (缺失 {missing_pct:.1f}%)")
        
        # 2. 特征工程
        logging.info("\n步骤2: 特征工程...")
        feature_df, feature_names = extract_features(df)
        
        if feature_df.empty:
            logging.error("特征提取失败，程序终止")
            return
        
        # 3. 数据标准化
        logging.info("步骤3: 数据标准化...")
        scaler = StandardScaler()
        X_scaled = scaler.fit_transform(feature_df)
        
        logging.info(f"标准化完成，特征矩阵维度: {X_scaled.shape}")
        
        # 4. 执行多种聚类算法
        logging.info("步骤4: 执行聚类算法...")
        labels_dict = {}
        
        # 自动寻找最优聚类配置
        optimal_labels, optimal_config, all_results = find_optimal_clustering_config(X_scaled, feature_names)
        if optimal_config is not None:
            labels_dict[f'最优_{optimal_config["method"]}'] = optimal_labels
            optimal_n_clusters = optimal_config['n_clusters']
        else:
            optimal_n_clusters = 5
        
        # DBSCAN算法已移除
        
        # 层次聚类
        hierarchical_labels, hierarchical_scores = perform_hierarchical_clustering(X_scaled, feature_names, n_clusters=optimal_n_clusters)
        labels_dict['层次聚类'] = hierarchical_labels
        
        # 5. 可视化分析
        logging.info("步骤5: 生成可视化图表...")
        create_clustering_visualizations(X_scaled, labels_dict, feature_names, df)
        
        # 6. 生成分析报告
        logging.info("步骤6: 生成聚类分析报告...")
        report = create_cluster_analysis_report(df, labels_dict, feature_names)
        
        # 7. 保存结果
        logging.info("步骤7: 保存聚类结果...")
        
        # 将聚类结果添加到原始数据框
        result_df = df.copy()
        for method_name, labels in labels_dict.items():
            if labels is not None:
                result_df[f'{method_name}_聚类'] = labels
        
        # 添加特征数据
        for i, feature_name in enumerate(feature_names):
            result_df[f'特征_{feature_name}'] = feature_df.iloc[:, i]
        
        # 保存到CSV
        result_df.to_csv(OUTPUT_CSV_PATH, index=False, encoding='utf-8-sig')
        logging.info(f"聚类结果已保存到: {OUTPUT_CSV_PATH}")
        
        # 保存分析报告
        import json
        
        # 转换numpy类型为Python原生类型
        def convert_numpy_types(obj):
            if isinstance(obj, dict):
                return {key: convert_numpy_types(value) for key, value in obj.items()}
            elif isinstance(obj, list):
                return [convert_numpy_types(item) for item in obj]
            elif isinstance(obj, np.integer):
                return int(obj)
            elif isinstance(obj, np.floating):
                return float(obj)
            elif isinstance(obj, np.ndarray):
                return obj.tolist()
            else:
                return obj
        
        report_serializable = convert_numpy_types(report)
        
        report_path = os.path.join(OUTPUT_DIR, "聚类分析报告.json")
        with open(report_path, 'w', encoding='utf-8') as f:
            json.dump(report_serializable, f, ensure_ascii=False, indent=2)
        logging.info(f"分析报告已保存到: {report_path}")
        
        # 8. 输出总结
        logging.info("\n" + "="*60)
        logging.info("聚类分析总结")
        logging.info("="*60)
        logging.info(f"处理城市数量: {len(df)}")
        logging.info(f"使用特征数量: {len(feature_names)}")
        logging.info(f"聚类方法: {', '.join(labels_dict.keys())}")
        
        # 输出最佳聚类结果
        if optimal_config is not None:
            logging.info(f"最优聚类方法: {optimal_config['method']}")
            logging.info(f"最优聚类数: {optimal_config['n_clusters']}")
            logging.info(f"综合评分: {optimal_config['composite_score']:.3f}")
        
        # DBSCAN相关输出已移除
        
        logging.info(f"\n输出文件:")
        logging.info(f"- 预处理合并数据: {PREPROCESSED_DATA_PATH}")
        logging.info(f"- 聚类结果: {OUTPUT_CSV_PATH}")
        logging.info(f"- 可视化图表: {CHART_DIR}")
        logging.info(f"- 分析报告: {report_path}")
        logging.info(f"- 日志文件: {log_file}")
        
        logging.info("\n聚类分析完成！")
        
    except Exception as e:
        logging.error(f"处理过程中发生错误: {e}")
        import traceback
        logging.error(traceback.format_exc())
        sys.exit(1)

if __name__ == "__main__":
    main()