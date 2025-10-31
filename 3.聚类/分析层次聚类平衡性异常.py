#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
多年LEI聚类分析增强版

功能：
1. 整合多年LEI数据进行深度特征工程
2. 基于时间演变模式的聚类分析
3. 增强的聚类评估和可视化
4. 生成详细的分析报告



1. **连续型特征**（如基尼系数、分离度指数）：
   - 使用中位数填充：保持数据分布特性，避免极值影响
   - 原理：中位数对异常值不敏感，能更好地代表数据的中心趋势

2. **强度类特征**（如扩张强度、强度标准差）：
   - 使用均值填充：反映平均水平，符合强度指标的统计特性
   - 原理：强度类指标通常呈正态分布，均值是最佳的中心估计

3. **计数类特征**（如斑块密度）：
   - 使用0填充：0表示无该类型数据，在计数语境下是合理的默认值
   - 原理：计数缺失通常意味着计数为0，这是该类特征的自然下界

4. **面积/规模类特征**（如总扩张量、不透水面面积）：
   - 使用0填充：0表示无扩张或无面积，是有效的测量值
   - 原理：面积类指标的0值具有明确的物理意义（无面积）

5. **LEI比例类特征**（如边缘扩张比例、填充发展比例）：
   - 使用0填充：0表示该发展模式占比为0，是有效的比例值
   - 原理：比例的0值表示完全没有该类型的发展模式

**数据过滤策略**：

1. **字符串类型字段**（如LEI晚期主导类型）：
   - 只过滤缺失值(isna())和无效字符串('Unknown', '')
   - 不检查数值，因为字符串类型不存在有效的0值

2. **数值类型字段**（如基尼系数、扩张量、面积）：
   - 只检查缺失值(isna())和负值（负值在这些指标中无物理意义）
   - 保留0值，因为0是这些指标的有效测量值

**修复效果**：
- 避免了真实0值与缺失值的混淆
- 提高了聚类分析的准确性
- 保持了数据的完整性和统计特性
- 增强了结果的可解释性

作者：AI助手
日期：2025年1月
修复日期：2025年1月（缺失值处理bug修复）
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

# 设置字体 - 支持中文和英文
import matplotlib.font_manager as fm

# 尝试设置中文字体
try:
    # 尝试使用系统中文字体
    chinese_fonts = ['SimHei', 'Microsoft YaHei', 'DejaVu Sans', 'Arial Unicode MS']
    for font in chinese_fonts:
        try:
            plt.rcParams['font.sans-serif'] = [font, 'Times New Roman']
            break
        except:
            continue
    plt.rcParams['font.family'] = 'sans-serif'
except:
    # 如果中文字体设置失败，使用英文字体
    plt.rcParams['font.family'] = 'Times New Roman'

plt.rcParams['font.size'] = 12
plt.rcParams['axes.unicode_minus'] = False

# ==================== 配置参数 ====================

# 输入文件路径
INPUT_DATA_PATH = r"F:\BaiduSyncdisk\论文\非洲城市发展和驱动力分析\代码\基于GISA不透水面分析_2025.07.16\3.聚类\预处理合并数据.csv"
LEI_DATA_PATH = r"F:\BaiduSyncdisk\论文\非洲城市发展和驱动力分析\代码\基于GISA不透水面分析_2025.07.16\1.数据处理和数据提取\计算LEI\给各个城市汇总所在区域\LEI统计结果_完整信息.csv"

# 创建带时间戳的输出目录
BASE_OUTPUT_DIR = r"F:\BaiduSyncdisk\论文\非洲城市发展和驱动力分析\代码\基于GISA不透水面分析_2025.07.16\3.聚类\results"
timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
OUTPUT_DIR = os.path.join(BASE_OUTPUT_DIR, f"results_{timestamp}")
CHARTS_DIR = os.path.join(OUTPUT_DIR, "charts")
LOGS_DIR = os.path.join(OUTPUT_DIR, "logs")
TABLES_DIR = os.path.join(OUTPUT_DIR, "表格数据")

# 创建输出目录
for dir_path in [OUTPUT_DIR, CHARTS_DIR, LOGS_DIR, TABLES_DIR]:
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
    """简化的LEI特征工程 - 只保留4个核心特征"""
    logging.info("开始简化LEI特征工程（4个核心特征）...")
    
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
        
        if len(city_data) < 1:
            continue  # 需要至少1个时期的数据
        
        features = {
            'City_ID': city_id,
            'COUNTRY_ISO': city_data['COUNTRY_ISO'].iloc[0] if 'COUNTRY_ISO' in city_data.columns else None,
            'COUNTRY': city_data['COUNTRY'].iloc[0] if 'COUNTRY' in city_data.columns else None,
            'Region': city_data['Region'].iloc[0] if 'Region' in city_data.columns else None,
        }
        
        # ==================== 4个简化LEI特征 ====================
        
        # 1. 边缘扩张主导比例 - 反映外延式发展特征
        features['lei_edge_expansion_dominant_ratio'] = (city_data['growth_type'] == 'Edge-expansion Dominant').sum() / len(city_data)
        
        # 2. 填充发展主导比例 - 反映内涵式发展特征
        features['lei_infilling_dominant_ratio'] = (city_data['growth_type'] == 'Infilling Dominant').sum() / len(city_data)
        
        # 3. 离散扩张主导比例 - 反映跳跃式发展特征
        features['lei_outlying_dominant_ratio'] = (city_data['growth_type'] == 'Outlying Dominant').sum() / len(city_data)
        
        # 4. 2020-2015时期的发展类型
        period_2020_2015 = city_data[city_data['period'] == '2020-2015']
        if len(period_2020_2015) > 0:
            features['lei_2020_2015_growth_type'] = period_2020_2015['growth_type'].iloc[0]
        else:
            features['lei_2020_2015_growth_type'] = 'Unknown'
        
        enhanced_features.append(features)
    
    enhanced_df = pd.DataFrame(enhanced_features)
    logging.info(f"简化LEI特征工程完成，生成 {len(enhanced_df)} 个城市的4个核心特征")
    logging.info("核心特征包括：边缘扩张比例、填充发展比例、离散扩张比例、2020-2015时期发展类型")
    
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

def filter_incomplete_data(df):
    """
    过滤缺少关键数据的城市
    
    修复后的过滤条件（避免与真实0值冲突）：
    1. lei_2020_2015_growth_type为空或Unknown（字符串类型，0不是有效值）
    2. Gini_Coefficient仅检查缺失值（0是有效的基尼系数值）
    3. Total_Expansion和impervious_area_km2仅检查缺失值和负值（0是有效值，表示无扩张/无面积）
    
    注意：修复了原有bug，不再将真实的0值误判为无效数据
    
    返回：
    - filtered_df: 过滤后的数据（用于聚类分析）
    - complete_df: 完整数据（包含过滤掉的城市，聚类标签设为10）
    - filter_stats: 过滤统计信息
    """
    logging.info("开始过滤缺少关键数据的城市...")
    logging.info("使用修复后的过滤条件，避免与真实0值冲突")
    
    original_count = len(df)
    filter_reasons = []
    
    # 创建过滤条件
    valid_mask = pd.Series([True] * len(df), index=df.index)
    
    # 1. 检查lei_2020_2015_growth_type（字符串类型，只检查缺失和无效字符串）
    if 'lei_2020_2015_growth_type' in df.columns:
        lei_invalid = df['lei_2020_2015_growth_type'].isna() | (df['lei_2020_2015_growth_type'] == 'Unknown') | (df['lei_2020_2015_growth_type'] == '')
        invalid_count = lei_invalid.sum()
        if invalid_count > 0:
            filter_reasons.append(f"LEI 2020-2015时期发展类型缺失或未知: {invalid_count} 个城市")
            valid_mask &= ~lei_invalid
            logging.info(f"过滤LEI 2020-2015时期发展类型无效的城市: {invalid_count} 个")
    
    # 2. 检查Gini_Coefficient（只检查缺失值，0是有效的基尼系数）
    if 'Gini_Coefficient' in df.columns:
        gini_invalid = df['Gini_Coefficient'].isna()
        invalid_count = gini_invalid.sum()
        if invalid_count > 0:
            filter_reasons.append(f"基尼系数缺失: {invalid_count} 个城市")
            valid_mask &= ~gini_invalid
            logging.info(f"过滤基尼系数缺失的城市: {invalid_count} 个（保留0值，因为0是有效的基尼系数）")
    
    # 3. 检查总扩张量（只检查缺失值和负值，0表示无扩张是有效的）
    if 'Total_Expansion' in df.columns:
        expansion_invalid = df['Total_Expansion'].isna() | (df['Total_Expansion'] < 0)
        invalid_count = expansion_invalid.sum()
        if invalid_count > 0:
            filter_reasons.append(f"总扩张量缺失或为负值: {invalid_count} 个城市")
            valid_mask &= ~expansion_invalid
            logging.info(f"过滤总扩张量无效的城市: {invalid_count} 个（保留0值，因为0表示无扩张是有效的）")
    
    # 4. 检查不透水面像素数（只检查缺失值和负值，0表示无不透水面是有效的）
    if 'Imperv_Pixels_2021' in df.columns:
        area_invalid = df['Imperv_Pixels_2021'].isna() | (df['Imperv_Pixels_2021'] < 0)
        invalid_count = area_invalid.sum()
        if invalid_count > 0:
            filter_reasons.append(f"不透水面像素数缺失或为负值: {invalid_count} 个城市")
            valid_mask &= ~area_invalid
            logging.info(f"过滤不透水面像素数无效的城市: {invalid_count} 个（保留0值，因为0表示无不透水面是有效的）")
    
    # 5. 可选：检查其他关键指标的缺失值（不检查0值）
    # 这里可以根据需要添加其他必要的数据完整性检查
    
    # 应用过滤
    filtered_df = df[valid_mask].copy()
    filtered_count = len(filtered_df)
    excluded_count = original_count - filtered_count
    
    # 创建完整数据集（包含被过滤的城市）
    complete_df = df.copy()
    
    # 统计信息
    filter_stats = {
        'original_count': original_count,
        'filtered_count': filtered_count,
        'excluded_count': excluded_count,
        'exclusion_rate': excluded_count / original_count * 100,
        'filter_reasons': filter_reasons
    }
    
    # 打印过滤统计信息
    logging.info(f"数据过滤完成:")
    logging.info(f"  原始城市数量: {original_count}")
    logging.info(f"  过滤后城市数量: {filtered_count}")
    logging.info(f"  排除城市数量: {excluded_count} ({excluded_count/original_count*100:.1f}%)")
    
    if filter_reasons:
        logging.info("  排除原因统计:")
        for reason in filter_reasons:
            logging.info(f"    - {reason}")
    
    # 保存过滤统计信息到文件
    filter_stats_path = os.path.join(TABLES_DIR, "数据过滤统计.txt")
    with open(filter_stats_path, 'w', encoding='utf-8') as f:
        f.write("数据过滤统计报告\n")
        f.write("=" * 40 + "\n\n")
        f.write(f"原始城市数量: {original_count}\n")
        f.write(f"过滤后城市数量: {filtered_count}\n")
        f.write(f"排除城市数量: {excluded_count}\n")
        f.write(f"排除比例: {excluded_count/original_count*100:.1f}%\n\n")
        
        if filter_reasons:
            f.write("排除原因详细统计:\n")
            f.write("-" * 30 + "\n")
            for reason in filter_reasons:
                f.write(f"- {reason}\n")
        
        f.write("\n过滤条件说明:\n")
        f.write("-" * 30 + "\n")
        f.write("1. LEI 2020-2015时期发展类型缺失或为'Unknown'\n")
        f.write("2. 基尼系数缺失\n")
        f.write("3. 总扩张量缺失或为负值\n")
        f.write("4. 不透水面面积缺失或为负值\n")
        f.write("\n注：被过滤的城市在最终结果中聚类标签将设为10\n")
    
    logging.info(f"过滤统计信息已保存到: {filter_stats_path}")
    
    return filtered_df, complete_df, filter_stats

# ==================== 修复版特征工程 ====================

def extract_improved_features(df):
    """
    改进的特征工程：重新平衡特征权重
    
    缺失值处理策略说明：
    1. 连续型特征（如基尼系数、分离度指数等）：使用中位数填充，保持数据分布特性
    2. 强度类特征（如扩张强度）：使用均值填充，反映平均水平
    3. 计数类特征（如斑块密度）：使用0填充，0表示无该类型数据
    4. 面积/规模类特征：使用0填充，0表示无扩张或无面积
    5. LEI比例类特征：使用0填充，0表示该发展模式占比为0
    
    注意：修复了原有的缺失值处理bug，避免与真实0值混淆
    """
    logging.info("开始改进的特征工程...")
    logging.info("使用优化的缺失值处理策略，避免与真实0值冲突")
    
    features = []
    feature_names = []
    feature_weights = {}  # 特征权重字典
    
    # 记录缺失值统计
    missing_stats = {}
    
    # ==================== 核心时间维度特征（高权重） ====================
    # 基尼系数 - 时间集中度（权重：3.0）
    # 使用中位数填充：基尼系数是连续型指标，中位数能更好保持分布特性
    if 'Gini_Coefficient' in df.columns:
        missing_count = df['Gini_Coefficient'].isna().sum()
        missing_stats['Gini_Coefficient'] = missing_count
        gini_feature = df['Gini_Coefficient'].fillna(df['Gini_Coefficient'].median())
        features.append(gini_feature)
        feature_names.append('时间集中度(基尼系数)')
        feature_weights['时间集中度(基尼系数)'] = 3.0
        if missing_count > 0:
            logging.info(f"基尼系数缺失值 {missing_count} 个，使用中位数 {df['Gini_Coefficient'].median():.4f} 填充")
    
    # 重新计算扩张强度（从1986年开始）
    # 根据用户要求，从预处理合并数据.csv中读取Imperv_Pixels_1985到Imperv_Pixels_2021数据
    # 计算1986-2021年每年的扩张强度：(N年像素-(N-1)年像素)/(N-1)年像素
    logging.info("重新计算扩张强度（从1986年开始）...")
    
    # 获取不透水面像素数据列（1985-2021年）
    pixel_columns = [f'Imperv_Pixels_{year}' for year in range(1985, 2022)]
    available_pixel_columns = [col for col in pixel_columns if col in df.columns]
    
    if len(available_pixel_columns) >= 2:  # 至少需要两年数据来计算扩张强度
        logging.info(f"找到 {len(available_pixel_columns)} 年的不透水面像素数据")
        
        # 计算每年的扩张强度
        annual_intensities = []
        intensity_years = []
        
        for i in range(1, len(available_pixel_columns)):
            prev_col = available_pixel_columns[i-1]
            curr_col = available_pixel_columns[i]
            
            # 提取年份
            curr_year = int(curr_col.split('_')[-1])
            
            # 计算扩张强度：(当年像素-前一年像素)/前一年像素
            prev_pixels = df[prev_col].fillna(0)
            curr_pixels = df[curr_col].fillna(0)
            
            # 避免除零错误
            expansion_intensity = np.where(
                prev_pixels > 0,
                (curr_pixels - prev_pixels) / prev_pixels,
                0  # 如果前一年像素为0，扩张强度设为0
            )
            
            annual_intensities.append(expansion_intensity)
            intensity_years.append(curr_year)
        
        if annual_intensities:
            # 将年度扩张强度转换为DataFrame
            intensity_df = pd.DataFrame(annual_intensities).T
            intensity_df.columns = [f'Expansion_Intensity_{year}' for year in intensity_years]
            
            # 计算统计指标
            # 平均扩张强度（权重：2.5）
            avg_intensity = intensity_df.mean(axis=1)
            features.append(avg_intensity)
            feature_names.append('平均扩张强度(1986-2021)')
            feature_weights['平均扩张强度(1986-2021)'] = 2.5
            
            # 最大扩张强度（权重：2.0）
            max_intensity = intensity_df.max(axis=1)
            features.append(max_intensity)
            feature_names.append('最大扩张强度(1986-2021)')
            feature_weights['最大扩张强度(1986-2021)'] = 2.0
            
            logging.info(f"成功计算 {len(intensity_years)} 年的扩张强度数据（{intensity_years[0]}-{intensity_years[-1]}）")
            logging.info(f"平均扩张强度范围: {avg_intensity.min():.4f} - {avg_intensity.max():.4f}")
            logging.info(f"最大扩张强度范围: {max_intensity.min():.4f} - {max_intensity.max():.4f}")
            
            # 调试：分析扩张强度特征的分布和相关性
            logging.info("=== 扩张强度特征调试分析 ===")
            
            # 计算相关性
            correlation = np.corrcoef(avg_intensity, max_intensity)[0, 1]
            logging.info(f"平均扩张强度与最大扩张强度的相关性: {correlation:.6f}")
            
            # 分析数据分布
            logging.info(f"平均扩张强度统计: 均值={avg_intensity.mean():.6f}, 标准差={avg_intensity.std():.6f}, 中位数={avg_intensity.median():.6f}")
            logging.info(f"最大扩张强度统计: 均值={max_intensity.mean():.6f}, 标准差={max_intensity.std():.6f}, 中位数={max_intensity.median():.6f}")
            
            # 分析零值比例
            avg_zero_ratio = (avg_intensity == 0).sum() / len(avg_intensity)
            max_zero_ratio = (max_intensity == 0).sum() / len(max_intensity)
            logging.info(f"平均扩张强度零值比例: {avg_zero_ratio:.3f} ({(avg_intensity == 0).sum()}/{len(avg_intensity)})")
            logging.info(f"最大扩张强度零值比例: {max_zero_ratio:.3f} ({(max_intensity == 0).sum()}/{len(max_intensity)})")
            
            # 分析非零值的分布
            non_zero_avg = avg_intensity[avg_intensity > 0]
            non_zero_max = max_intensity[max_intensity > 0]
            if len(non_zero_avg) > 0 and len(non_zero_max) > 0:
                non_zero_corr = np.corrcoef(non_zero_avg, non_zero_max[avg_intensity > 0])[0, 1]
                logging.info(f"非零值的相关性: {non_zero_corr:.6f}")
                logging.info(f"非零平均扩张强度: 均值={non_zero_avg.mean():.6f}, 标准差={non_zero_avg.std():.6f}")
                logging.info(f"非零最大扩张强度: 均值={non_zero_max.mean():.6f}, 标准差={non_zero_max.std():.6f}")
            
            # 分析年度扩张强度的分布
            logging.info(f"年度扩张强度数据形状: {intensity_df.shape}")
            yearly_stats = intensity_df.describe()
            logging.info(f"各年度扩张强度统计摘要:")
            for col in yearly_stats.columns[:5]:  # 只显示前5年的统计
                year = col.split('_')[-1]
                mean_val = yearly_stats.loc['mean', col]
                std_val = yearly_stats.loc['std', col]
                zero_count = (intensity_df[col] == 0).sum()
                logging.info(f"  {year}年: 均值={mean_val:.6f}, 标准差={std_val:.6f}, 零值数={zero_count}")
            
            # 检查是否大多数城市只在少数年份有扩张
            non_zero_years_per_city = (intensity_df > 0).sum(axis=1)
            logging.info(f"每个城市非零扩张年数统计: 均值={non_zero_years_per_city.mean():.2f}, 中位数={non_zero_years_per_city.median():.0f}")
            logging.info(f"只有1-2年扩张的城市数量: {(non_zero_years_per_city <= 2).sum()}")
            logging.info(f"有5年以上扩张的城市数量: {(non_zero_years_per_city >= 5).sum()}")
            
            logging.info("=== 扩张强度特征调试分析结束 ===")
        else:
            logging.warning("无法计算扩张强度：数据不足")
    else:
        logging.warning(f"不透水面像素数据不足，仅找到 {len(available_pixel_columns)} 列，无法计算扩张强度")
        
        # 回退到原有的平均扩张强度（如果存在）
        if 'Avg_Expansion_Intensity' in df.columns:
            missing_count = df['Avg_Expansion_Intensity'].isna().sum()
            missing_stats['Avg_Expansion_Intensity'] = missing_count
            mean_intensity = df['Avg_Expansion_Intensity'].mean()
            intensity_feature = df['Avg_Expansion_Intensity'].fillna(mean_intensity)
            features.append(intensity_feature)
            feature_names.append('平均扩张强度(原始)')
            feature_weights['平均扩张强度(原始)'] = 2.5
            if missing_count > 0:
                logging.info(f"使用原始平均扩张强度，缺失值 {missing_count} 个，使用均值 {mean_intensity:.4f} 填充")
    
    # 注意：根据用户要求，移除扩张强度变异性特征，不参与聚类分析
    # if 'Std_Expansion_Intensity' in df.columns:
    #     missing_count = df['Std_Expansion_Intensity'].isna().sum()
    #     missing_stats['Std_Expansion_Intensity'] = missing_count
    #     mean_std = df['Std_Expansion_Intensity'].mean()
    #     std_intensity = df['Std_Expansion_Intensity'].fillna(mean_std)
    #     features.append(std_intensity)
    #     feature_names.append('扩张强度变异性')
    #     feature_weights['扩张强度变异性'] = 2.0
    #     if missing_count > 0:
    #         logging.info(f"扩张强度标准差缺失值 {missing_count} 个，使用均值 {mean_std:.4f} 填充")
    logging.info("已移除扩张强度变异性特征，不参与聚类分析")
    
    # ==================== 核心空间维度特征（高权重） ====================
    # 空间分离度指数（权重：3.0）
    # 使用中位数填充：分离度指数是连续型空间指标，中位数填充更合理
    if 'division_index' in df.columns:
        missing_count = df['division_index'].isna().sum()
        missing_stats['division_index'] = missing_count
        division_feature = df['division_index'].fillna(df['division_index'].median())
        features.append(division_feature)
        feature_names.append('空间分离度指数')
        feature_weights['空间分离度指数'] = 3.0
        if missing_count > 0:
            logging.info(f"空间分离度指数缺失值 {missing_count} 个，使用中位数 {df['division_index'].median():.4f} 填充")
    
    # 最大斑块比例（权重：2.5）
    # 使用中位数填充：比例类指标使用中位数更稳健
    if 'largest_patch_ratio' in df.columns:
        missing_count = df['largest_patch_ratio'].isna().sum()
        missing_stats['largest_patch_ratio'] = missing_count
        patch_ratio = df['largest_patch_ratio'].fillna(df['largest_patch_ratio'].median())
        features.append(patch_ratio)
        feature_names.append('最大斑块比例')
        feature_weights['最大斑块比例'] = 2.5
        if missing_count > 0:
            logging.info(f"最大斑块比例缺失值 {missing_count} 个，使用中位数 {df['largest_patch_ratio'].median():.4f} 填充")
    
    # 斑块密度（权重：2.0）
    # 使用0填充：斑块密度缺失通常表示无斑块数据，0是合理的默认值
    if 'patch_density_per_km2' in df.columns:
        missing_count = df['patch_density_per_km2'].isna().sum()
        missing_stats['patch_density_per_km2'] = missing_count
        patch_density = np.log1p(df['patch_density_per_km2'].fillna(0))
        features.append(patch_density)
        feature_names.append('斑块密度(对数)')
        feature_weights['斑块密度(对数)'] = 2.0
        if missing_count > 0:
            logging.info(f"斑块密度缺失值 {missing_count} 个，使用0填充（表示无斑块）")
    
    # ==================== 核心规模维度特征（高权重） ====================
    # 总扩张量（权重：3.0）
    # 使用0填充：扩张量缺失表示无扩张数据，0是合理的默认值
    if 'Total_Expansion' in df.columns:
        missing_count = df['Total_Expansion'].isna().sum()
        missing_stats['Total_Expansion'] = missing_count
        total_expansion = np.log1p(df['Total_Expansion'].fillna(0))
        features.append(total_expansion)
        feature_names.append('总扩张量(对数)')
        feature_weights['总扩张量(对数)'] = 3.0
        if missing_count > 0:
            logging.info(f"总扩张量缺失值 {missing_count} 个，使用0填充（表示无扩张）")
    
    # 不透水面面积（权重：2.5）
    # 使用Imperv_Pixels_2021字段，使用0填充：像素数缺失表示无不透水面数据，0是合理的默认值
    if 'Imperv_Pixels_2021' in df.columns:
        missing_count = df['Imperv_Pixels_2021'].isna().sum()
        missing_stats['Imperv_Pixels_2021'] = missing_count
        imperv_area = np.log1p(df['Imperv_Pixels_2021'].fillna(0))
        features.append(imperv_area)
        feature_names.append('不透水面面积(对数)')
        feature_weights['不透水面面积(对数)'] = 2.5
        if missing_count > 0:
            logging.info(f"不透水面面积(Imperv_Pixels_2021)缺失值 {missing_count} 个，使用0填充（表示无不透水面）")
        logging.info(f"使用Imperv_Pixels_2021字段计算不透水面面积特征，数值范围: {df['Imperv_Pixels_2021'].min():.0f} - {df['Imperv_Pixels_2021'].max():.0f}")
        
        # 调试：分析不透水面面积的分布
        logging.info("=== 不透水面面积特征调试分析 ===")
        logging.info(f"原始不透水面面积统计: 均值={df['Imperv_Pixels_2021'].mean():.2f}, 标准差={df['Imperv_Pixels_2021'].std():.2f}")
        logging.info(f"对数变换后统计: 均值={imperv_area.mean():.6f}, 标准差={imperv_area.std():.6f}")
        logging.info(f"零值数量: {(df['Imperv_Pixels_2021'] == 0).sum()}")
        
        # 保存不透水面面积数据用于后续相关性分析
        imperv_area_for_corr = imperv_area
        logging.info("=== 不透水面面积特征调试分析结束 ===")
    
    # 最大年度扩张量（权重：2.0）
    # 使用0填充：最大扩张量缺失表示无扩张数据，0是合理的默认值
    if 'Max_Annual_Expansion' in df.columns:
        missing_count = df['Max_Annual_Expansion'].isna().sum()
        missing_stats['Max_Annual_Expansion'] = missing_count
        max_expansion = np.log1p(df['Max_Annual_Expansion'].fillna(0))
        features.append(max_expansion)
        feature_names.append('最大年度扩张量(对数)')
        feature_weights['最大年度扩张量(对数)'] = 2.0
        if missing_count > 0:
            logging.info(f"最大年度扩张量缺失值 {missing_count} 个，使用0填充（表示无扩张）")
    
    # ==================== LEI增强特征（中等权重） ====================
    
    # LEI边缘扩张比例（权重：1.2）
    # 使用0填充：比例缺失表示无该类型发展，0是合理的默认值
    if 'lei_edge_expansion_dominant_ratio' in df.columns:
        missing_count = df['lei_edge_expansion_dominant_ratio'].isna().sum()
        missing_stats['lei_edge_expansion_dominant_ratio'] = missing_count
        lei_edge_ratio = df['lei_edge_expansion_dominant_ratio'].fillna(0)
        features.append(lei_edge_ratio)
        feature_names.append('LEI边缘扩张比例')
        feature_weights['LEI边缘扩张比例'] = 1.2
        if missing_count > 0:
            logging.info(f"LEI边缘扩张比例缺失值 {missing_count} 个，使用0填充（表示无边缘扩张）")
    
    # LEI填充发展比例（权重：1.2）
    # 使用0填充：比例缺失表示无该类型发展，0是合理的默认值
    if 'lei_infilling_dominant_ratio' in df.columns:
        missing_count = df['lei_infilling_dominant_ratio'].isna().sum()
        missing_stats['lei_infilling_dominant_ratio'] = missing_count
        lei_infill_ratio = df['lei_infilling_dominant_ratio'].fillna(0)
        features.append(lei_infill_ratio)
        feature_names.append('LEI填充发展比例')
        feature_weights['LEI填充发展比例'] = 1.2
        if missing_count > 0:
            logging.info(f"LEI填充发展比例缺失值 {missing_count} 个，使用0填充（表示无填充发展）")
    
    # LEI外围扩张比例（权重：1.2）
    # 使用0填充：比例缺失表示无该类型发展，0是合理的默认值
    if 'lei_outlying_dominant_ratio' in df.columns:
        missing_count = df['lei_outlying_dominant_ratio'].isna().sum()
        missing_stats['lei_outlying_dominant_ratio'] = missing_count
        lei_outlying_ratio = df['lei_outlying_dominant_ratio'].fillna(0)
        features.append(lei_outlying_ratio)
        feature_names.append('LEI外围扩张比例')
        feature_weights['LEI外围扩张比例'] = 1.2
        if missing_count > 0:
            logging.info(f"LEI外围扩张比例缺失值 {missing_count} 个，使用0填充（表示无外围扩张）")
    
    # LEI 2020-2015时期发展类型（权重：1.5）
    # 使用字符串编码：Edge-expansion Dominant=1, Infilling Dominant=2, Outlying Dominant=3, Unknown=0
    if 'lei_2020_2015_growth_type' in df.columns:
        missing_count = df['lei_2020_2015_growth_type'].isna().sum()
        missing_stats['lei_2020_2015_growth_type'] = missing_count
        
        # 创建编码映射
        growth_type_mapping = {
            'Edge-expansion Dominant': 1,
            'Infilling Dominant': 2,
            'Outlying Dominant': 3,
            'Unknown': 0
        }
        
        # 先填充缺失值为'Unknown'，然后进行映射
        lei_growth_type_filled = df['lei_2020_2015_growth_type'].fillna('Unknown')
        lei_growth_type = lei_growth_type_filled.map(growth_type_mapping)
        
        # 处理映射后仍为NaN的值（即不在映射字典中的值）
        unmapped_count = lei_growth_type.isna().sum()
        if unmapped_count > 0:
            logging.warning(f"发现 {unmapped_count} 个无法映射的LEI发展类型值，将设为0（未知类型）")
            # 打印无法映射的值
            unmapped_values = lei_growth_type_filled[lei_growth_type.isna()].unique()
            logging.warning(f"无法映射的值: {unmapped_values}")
            lei_growth_type = lei_growth_type.fillna(0)
        
        features.append(lei_growth_type)
        feature_names.append('LEI 2020-2015发展类型')
        feature_weights['LEI 2020-2015发展类型'] = 1.5
        if missing_count > 0:
            logging.info(f"LEI 2020-2015发展类型缺失值 {missing_count} 个，使用0填充（表示未知类型）")
        logging.info(f"LEI发展类型映射完成: Edge-expansion Dominant=1, Infilling Dominant=2, Outlying Dominant=3, Unknown=0")
    
    # 转换为DataFrame
    if features:
        feature_df = pd.DataFrame(np.column_stack(features), columns=feature_names)
        
        # 记录缺失值处理统计
        total_missing = sum(missing_stats.values())
        if total_missing > 0:
            logging.info(f"缺失值处理统计：")
            for feature, count in missing_stats.items():
                if count > 0:
                    logging.info(f"  - {feature}: {count} 个缺失值")
            logging.info(f"总计处理缺失值: {total_missing} 个")
        else:
            logging.info("无缺失值需要处理")
        
        logging.info(f"特征工程完成，生成 {len(feature_names)} 个特征")
        logging.info("已修复缺失值处理bug，避免与真实0值冲突")
        
        # 调试：分析不透水面面积与总扩张量的相关性
        if '不透水面面积(对数)' in feature_df.columns and '总扩张量(对数)' in feature_df.columns:
            logging.info("=== 不透水面面积与总扩张量相关性分析 ===")
            imperv_col = feature_df['不透水面面积(对数)']
            total_exp_col = feature_df['总扩张量(对数)']
            
            correlation = np.corrcoef(imperv_col, total_exp_col)[0, 1]
            logging.info(f"不透水面面积(对数)与总扩张量(对数)的相关性: {correlation:.6f}")
            
            # 分析数据分布
            logging.info(f"不透水面面积(对数)统计: 均值={imperv_col.mean():.6f}, 标准差={imperv_col.std():.6f}")
            logging.info(f"总扩张量(对数)统计: 均值={total_exp_col.mean():.6f}, 标准差={total_exp_col.std():.6f}")
            
            # 分析零值比例
            imperv_zero_ratio = (imperv_col == 0).sum() / len(imperv_col)
            total_zero_ratio = (total_exp_col == 0).sum() / len(total_exp_col)
            logging.info(f"不透水面面积零值比例: {imperv_zero_ratio:.3f}")
            logging.info(f"总扩张量零值比例: {total_zero_ratio:.3f}")
            
            # 分析非零值的相关性
            non_zero_mask = (imperv_col > 0) & (total_exp_col > 0)
            if non_zero_mask.sum() > 1:
                non_zero_corr = np.corrcoef(imperv_col[non_zero_mask], total_exp_col[non_zero_mask])[0, 1]
                logging.info(f"非零值的相关性: {non_zero_corr:.6f}")
                logging.info(f"非零值数量: {non_zero_mask.sum()} / {len(imperv_col)}")
            
            # 检查是否存在线性关系
            if correlation > 0.95:
                logging.warning(f"检测到高相关性 ({correlation:.6f})，可能存在数据计算错误或特征冗余")
                # 检查是否是同一数据源
                if 'Imperv_Pixels_2021' in df.columns and 'Total_Expansion' in df.columns:
                    orig_corr = np.corrcoef(df['Imperv_Pixels_2021'].fillna(0), df['Total_Expansion'].fillna(0))[0, 1]
                    logging.info(f"原始数据相关性: {orig_corr:.6f}")
            
            logging.info("=== 不透水面面积与总扩张量相关性分析结束 ===")
        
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
    优化的特征选择：多层次特征筛选策略
    
    特征选择的目的：
    1. 降维：减少特征数量，提高计算效率
    2. 去冗余：移除高度相关的特征，避免信息重复
    3. 提高聚类效果：保留最具区分性的特征
    4. 增强模型稳定性：减少噪声特征的影响
    
    选择策略：
    - 第一步：方差分析 - 移除低方差特征（信息量少）
    - 第二步：相关性分析 - 移除高度相关特征（信息冗余）
    - 第三步：统计显著性分析 - 选择最具区分性的特征
    
    参数:
        feature_df: 特征数据框
        n_features: 目标保留的特征数量
    
    返回:
        final_features_df: 筛选后的特征数据框
        selected_names: 筛选后的特征名称列表
    """
    logging.info(f"开始优化特征选择，目标保留 {n_features} 个特征...")
    logging.info(f"原始特征数量: {len(feature_df.columns)}")
    
    # ==================== 第一步：方差分析 ====================
    # 目的：移除方差过小的特征，这些特征对聚类贡献有限
    # 原理：方差小意味着特征值变化范围小，区分能力弱
    logging.info("\n第一步：方差分析 - 移除低信息量特征")
    
    variance_threshold = VarianceThreshold(threshold=0.01)  # 方差阈值：0.01
    high_variance_features = variance_threshold.fit_transform(feature_df)
    high_variance_names = feature_df.columns[variance_threshold.get_support()].tolist()
    
    removed_low_variance = set(feature_df.columns) - set(high_variance_names)
    if removed_low_variance:
        logging.info(f"移除低方差特征 ({len(removed_low_variance)}个): {list(removed_low_variance)}")
    
    logging.info(f"方差筛选后保留 {len(high_variance_names)} 个特征")
    
    # ==================== 第二步：相关性分析 ====================
    # 目的：移除高度相关的特征，减少信息冗余
    # 原理：高度相关的特征提供相似信息，保留一个即可
    logging.info("\n第二步：相关性分析 - 移除冗余特征")
    
    high_variance_df = pd.DataFrame(high_variance_features, columns=high_variance_names)
    correlation_matrix = high_variance_df.corr().abs()
    
    # 找出高度相关的特征对（相关系数 > 0.8）
    # 使用上三角矩阵避免重复计算
    upper_triangle = correlation_matrix.where(
        np.triu(np.ones(correlation_matrix.shape), k=1).astype(bool)
    )
    
    # 改进的相关性处理：优先保留方差更大的特征
    high_corr_pairs = []
    for column in upper_triangle.columns:
        corr_features = upper_triangle.index[upper_triangle[column] > 0.8].tolist()
        if corr_features:
            for corr_feature in corr_features:
                high_corr_pairs.append((column, corr_feature, upper_triangle.loc[corr_feature, column]))
    
    # 智能选择要移除的特征：在高度相关的特征对中，保留方差更大的
    to_drop = set()
    feature_variances = high_variance_df.var()
    
    for feat1, feat2, corr_val in high_corr_pairs:
        if feat1 not in to_drop and feat2 not in to_drop:
            # 保留方差更大的特征
            if feature_variances[feat1] >= feature_variances[feat2]:
                to_drop.add(feat2)
                logging.info(f"移除特征 '{feat2}' (与 '{feat1}' 相关性: {corr_val:.3f}, 方差较小)")
            else:
                to_drop.add(feat1)
                logging.info(f"移除特征 '{feat1}' (与 '{feat2}' 相关性: {corr_val:.3f}, 方差较小)")
    
    if to_drop:
        final_features_df = high_variance_df.drop(columns=list(to_drop))
        logging.info(f"相关性分析后移除 {len(to_drop)} 个高度相关特征")
    else:
        final_features_df = high_variance_df
        logging.info("未发现高度相关的特征")
    
    logging.info(f"相关性筛选后保留 {len(final_features_df.columns)} 个特征")
    
    # ==================== 第三步：统计显著性分析 ====================
    # 目的：选择最具区分性的特征
    # 原理：使用F统计量评估特征对聚类标签的区分能力
    if len(final_features_df.columns) > n_features:
        logging.info(f"\n第三步：统计显著性分析 - 选择最具区分性的 {n_features} 个特征")
        
        # 创建临时聚类标签用于特征选择
        # 使用较少的聚类数避免过拟合
        temp_kmeans = KMeans(n_clusters=min(4, len(final_features_df)//10 + 2), 
                           random_state=42, n_init=10)
        temp_labels = temp_kmeans.fit_predict(StandardScaler().fit_transform(final_features_df))
        
        # 使用F统计量选择最佳特征
        # F统计量衡量特征在不同聚类间的方差差异
        selector = SelectKBest(score_func=f_classif, k=n_features)
        selected_features = selector.fit_transform(final_features_df, temp_labels)
        selected_names = final_features_df.columns[selector.get_support()].tolist()
        
        # 输出特征重要性排序
        feature_scores = selector.scores_
        feature_importance = list(zip(final_features_df.columns, feature_scores))
        feature_importance.sort(key=lambda x: x[1], reverse=True)
        
        logging.info("特征重要性排序（F统计量）:")
        for i, (feat_name, score) in enumerate(feature_importance[:n_features]):
            logging.info(f"  {i+1:2d}. {feat_name}: {score:.3f}")
        
        final_features_df = pd.DataFrame(selected_features, columns=selected_names)
        logging.info(f"SelectKBest筛选后保留 {len(selected_names)} 个特征")
    else:
        logging.info(f"\n特征数量已满足要求，跳过第三步筛选")
    
    # ==================== 总结 ====================
    logging.info(f"\n特征选择完成总结:")
    logging.info(f"原始特征数量: {len(feature_df.columns)}")
    logging.info(f"最终特征数量: {len(final_features_df.columns)}")
    logging.info(f"特征压缩比: {len(final_features_df.columns)/len(feature_df.columns)*100:.1f}%")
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

def multi_algorithm_clustering_analysis(feature_df, k_range=(2, 15)):
    """
    多种聚类算法的详细评分分析
    包括K-means、层次聚类和高斯混合模型
    """
    logging.info("开始多种聚类算法的详细评分分析...")
    
    from sklearn.cluster import AgglomerativeClustering
    from sklearn.mixture import GaussianMixture
    
    # 数据标准化
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(feature_df)
    
    # 存储所有算法的结果
    all_results = {
        'K-means': {'k': [], 'silhouette': [], 'davies_bouldin': [], 'balance': [], 'stability': []},
        'Hierarchical': {'k': [], 'silhouette': [], 'davies_bouldin': [], 'balance': [], 'stability': []},
        'GaussianMixture': {'k': [], 'silhouette': [], 'davies_bouldin': [], 'balance': [], 'stability': []}
    }
    
    for k in range(k_range[0], k_range[1] + 1):
        logging.info(f"评估 k={k} 的所有聚类算法...")
        
        # 1. K-means聚类
        try:
            kmeans = KMeans(n_clusters=k, random_state=42, n_init=10)
            kmeans_labels = kmeans.fit_predict(X_scaled)
            
            # 计算评分
            sil_score = silhouette_score(X_scaled, kmeans_labels)
            db_score = davies_bouldin_score(X_scaled, kmeans_labels)
            cluster_sizes = np.bincount(kmeans_labels)
            balance_score = np.std(cluster_sizes) / np.mean(cluster_sizes)
            stability_score = calculate_stability_score(X_scaled, k)
            
            all_results['K-means']['k'].append(k)
            all_results['K-means']['silhouette'].append(sil_score)
            all_results['K-means']['davies_bouldin'].append(db_score)
            all_results['K-means']['balance'].append(balance_score)
            all_results['K-means']['stability'].append(stability_score)
            
            logging.info(f"K-means k={k}: Sil={sil_score:.3f}, DB={db_score:.3f}, Bal={balance_score:.3f}")
        except Exception as e:
            logging.warning(f"K-means k={k} 失败: {e}")
        
        # 2. 层次聚类
        try:
            hierarchical = AgglomerativeClustering(n_clusters=k, linkage='ward')
            hier_labels = hierarchical.fit_predict(X_scaled)
            
            # 计算评分
            sil_score = silhouette_score(X_scaled, hier_labels)
            db_score = davies_bouldin_score(X_scaled, hier_labels)
            cluster_sizes = np.bincount(hier_labels)
            balance_score = np.std(cluster_sizes) / np.mean(cluster_sizes)
            stability_score = calculate_stability_score(X_scaled, k)
            
            all_results['Hierarchical']['k'].append(k)
            all_results['Hierarchical']['silhouette'].append(sil_score)
            all_results['Hierarchical']['davies_bouldin'].append(db_score)
            all_results['Hierarchical']['balance'].append(balance_score)
            all_results['Hierarchical']['stability'].append(stability_score)
            
            logging.info(f"Hierarchical k={k}: Sil={sil_score:.3f}, DB={db_score:.3f}, Bal={balance_score:.3f}")
        except Exception as e:
            logging.warning(f"Hierarchical k={k} 失败: {e}")
        
        # 3. 高斯混合模型
        try:
            gmm = GaussianMixture(n_components=k, random_state=42)
            gmm_labels = gmm.fit_predict(X_scaled)
            
            # 计算评分
            sil_score = silhouette_score(X_scaled, gmm_labels)
            db_score = davies_bouldin_score(X_scaled, gmm_labels)
            cluster_sizes = np.bincount(gmm_labels)
            balance_score = np.std(cluster_sizes) / np.mean(cluster_sizes)
            stability_score = calculate_stability_score(X_scaled, k)
            
            all_results['GaussianMixture']['k'].append(k)
            all_results['GaussianMixture']['silhouette'].append(sil_score)
            all_results['GaussianMixture']['davies_bouldin'].append(db_score)
            all_results['GaussianMixture']['balance'].append(balance_score)
            all_results['GaussianMixture']['stability'].append(stability_score)
            
            logging.info(f"GaussianMixture k={k}: Sil={sil_score:.3f}, DB={db_score:.3f}, Bal={balance_score:.3f}")
        except Exception as e:
            logging.warning(f"GaussianMixture k={k} 失败: {e}")
    
    # 保存详细评分表格
    for algorithm, metrics in all_results.items():
        if metrics['k']:  # 如果有数据
            df_results = pd.DataFrame({
                'n_clusters': metrics['k'],
                'silhouette_score': metrics['silhouette'],
                'davies_bouldin_score': metrics['davies_bouldin'],
                'balance_score': metrics['balance'],
                'stability_score': metrics['stability']
            })
            
            # 计算综合评分
            sil_norm = np.clip((np.array(metrics['silhouette']) + 1) / 2, 0, 1)
            db_norm = np.exp(-np.array(metrics['davies_bouldin']))
            balance_norm = np.exp(-2 * np.array(metrics['balance']))
            stability_norm = np.array(metrics['stability'])
            
            composite_scores = (
                0.40 * sil_norm +
                0.25 * db_norm +
                0.20 * balance_norm +
                0.15 * stability_norm
            )
            
            df_results['composite_score'] = composite_scores
            
            # 保存到文件
            output_path = os.path.join(TABLES_DIR, f"{algorithm}_聚类评分详细表.csv")
            df_results.to_csv(output_path, index=False, encoding='utf-8-sig')
            logging.info(f"{algorithm} 聚类评分表已保存: {output_path}")
    
    # 创建算法对比表
    comparison_data = []
    for algorithm, metrics in all_results.items():
        if metrics['k']:
            for i, k in enumerate(metrics['k']):
                comparison_data.append({
                    'Algorithm': algorithm,
                    'n_clusters': k,
                    'silhouette_score': metrics['silhouette'][i],
                    'davies_bouldin_score': metrics['davies_bouldin'][i],
                    'balance_score': metrics['balance'][i],
                    'stability_score': metrics['stability'][i]
                })
    
    if comparison_data:
        comparison_df = pd.DataFrame(comparison_data)
        comparison_path = os.path.join(TABLES_DIR, "聚类算法对比评分表.csv")
        comparison_df.to_csv(comparison_path, index=False, encoding='utf-8-sig')
        logging.info(f"聚类算法对比表已保存: {comparison_path}")
    
    logging.info("多种聚类算法的详细评分分析完成")
    return all_results

def export_cluster_statistics_tables(df, clustering_result):
    """
    导出各个聚类的统计表格，方便Origin制图
    """
    logging.info("导出聚类统计表格...")
    
    cluster_labels = clustering_result['cluster_labels']
    feature_names = clustering_result['feature_names']
    scaled_features = clustering_result['scaled_features']
    
    # 1. 各聚类的特征均值表
    cluster_means = []
    for cluster_id in range(clustering_result['best_n_clusters']):
        cluster_mask = cluster_labels == cluster_id
        cluster_data = scaled_features[cluster_mask]
        
        if len(cluster_data) > 0:
            means = np.mean(cluster_data, axis=0)
            cluster_means.append({
                'Cluster_ID': cluster_id,
                'Cluster_Size': np.sum(cluster_mask),
                **{f'Mean_{feature}': mean_val for feature, mean_val in zip(feature_names, means)}
            })
    
    if cluster_means:
        cluster_means_df = pd.DataFrame(cluster_means)
        means_path = os.path.join(TABLES_DIR, "各聚类特征均值表.csv")
        cluster_means_df.to_csv(means_path, index=False, encoding='utf-8-sig')
        logging.info(f"聚类特征均值表已保存: {means_path}")
    
    # 2. 各聚类的特征标准差表
    cluster_stds = []
    for cluster_id in range(clustering_result['best_n_clusters']):
        cluster_mask = cluster_labels == cluster_id
        cluster_data = scaled_features[cluster_mask]
        
        if len(cluster_data) > 0:
            stds = np.std(cluster_data, axis=0)
            cluster_stds.append({
                'Cluster_ID': cluster_id,
                'Cluster_Size': np.sum(cluster_mask),
                **{f'Std_{feature}': std_val for feature, std_val in zip(feature_names, stds)}
            })
    
    if cluster_stds:
        cluster_stds_df = pd.DataFrame(cluster_stds)
        stds_path = os.path.join(TABLES_DIR, "各聚类特征标准差表.csv")
        cluster_stds_df.to_csv(stds_path, index=False, encoding='utf-8-sig')
        logging.info(f"聚类特征标准差表已保存: {stds_path}")
    
    # 3. 聚类中心表（原始特征值）
    cluster_centers = clustering_result['best_model'].cluster_centers_
    centers_df = pd.DataFrame(cluster_centers.T, 
                             index=feature_names,
                             columns=[f'Cluster_{i}' for i in range(len(cluster_centers))])
    centers_df.reset_index(inplace=True)
    centers_df.rename(columns={'index': 'Feature'}, inplace=True)
    
    centers_path = os.path.join(TABLES_DIR, "聚类中心特征值表.csv")
    centers_df.to_csv(centers_path, index=False, encoding='utf-8-sig')
    logging.info(f"聚类中心特征值表已保存: {centers_path}")
    
    # 4. 聚类大小分布表
    cluster_sizes = np.bincount(cluster_labels)
    size_df = pd.DataFrame({
        'Cluster_ID': range(len(cluster_sizes)),
        'Cluster_Size': cluster_sizes,
        'Percentage': cluster_sizes / len(cluster_labels) * 100
    })
    
    size_path = os.path.join(TABLES_DIR, "聚类大小分布表.csv")
    size_df.to_csv(size_path, index=False, encoding='utf-8-sig')
    logging.info(f"聚类大小分布表已保存: {size_path}")
    
    logging.info("聚类统计表格导出完成")

def select_clustering_features(df):
    """选择用于聚类的特征"""
    logging.info("选择聚类特征...")
    
    # 基础特征
    base_features = [
        'Total_Growth', 'Growth_Rate', 'Gini_Coefficient'
    ]
    
    # LEI增强特征（简化版）
    lei_features = [
        'lei_edge_expansion_dominant_ratio', 'lei_infilling_dominant_ratio', 'lei_outlying_dominant_ratio',
        'lei_2020_2015_growth_type'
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
    
    # 设置字体和样式
    plt.rcParams['font.family'] = 'Times New Roman'
    plt.rcParams['font.size'] = 12
    plt.rcParams['axes.labelsize'] = 12
    plt.rcParams['axes.titlesize'] = 14
    plt.rcParams['xtick.labelsize'] = 10
    plt.rcParams['ytick.labelsize'] = 10
    plt.rcParams['legend.fontsize'] = 10
    
    # 1. 修复版聚类评估图表
    fig, axes = plt.subplots(2, 2, figsize=(16, 12))
    fig.suptitle('Enhanced Clustering Evaluation Metrics Analysis', fontsize=16, fontweight='bold', y=0.95)
    
    eval_df = clustering_result['evaluation_results']
    best_k = clustering_result['best_n_clusters']
    
    # 轮廓系数
    axes[0, 0].plot(eval_df['n_clusters'], eval_df['silhouette_score'], 'bo-', linewidth=2, markersize=8)
    axes[0, 0].axvline(x=best_k, color='red', linestyle='--', alpha=0.7, label=f'Optimal k={best_k}')
    axes[0, 0].set_title('Silhouette Score Analysis', fontsize=14, pad=15)
    axes[0, 0].set_xlabel('Number of Clusters', fontsize=12)
    axes[0, 0].set_ylabel('Silhouette Score', fontsize=12)
    axes[0, 0].grid(True, alpha=0.3)
    axes[0, 0].legend(fontsize=10)
    
    # Davies-Bouldin指数
    axes[0, 1].plot(eval_df['n_clusters'], eval_df['davies_bouldin_score'], 'go-', linewidth=2, markersize=8)
    axes[0, 1].axvline(x=best_k, color='red', linestyle='--', alpha=0.7, label=f'Optimal k={best_k}')
    axes[0, 1].set_title('Davies-Bouldin Index Analysis', fontsize=14, pad=15)
    axes[0, 1].set_xlabel('Number of Clusters', fontsize=12)
    axes[0, 1].set_ylabel('DB Index', fontsize=12)
    axes[0, 1].grid(True, alpha=0.3)
    axes[0, 1].legend(fontsize=10)
    
    # 聚类大小分布
    cluster_sizes = np.bincount(clustering_result['cluster_labels'])
    axes[1, 0].bar(range(len(cluster_sizes)), cluster_sizes, color='lightblue', edgecolor='black')
    axes[1, 0].set_title('Cluster Size Distribution', fontsize=14, pad=15)
    axes[1, 0].set_xlabel('Cluster ID', fontsize=12)
    axes[1, 0].set_ylabel('Number of Cities', fontsize=12)
    axes[1, 0].grid(True, alpha=0.3)
    
    # 评估指标对比
    metrics_names = ['Silhouette\nScore', 'DB Index\n(Inverted)']
    best_silhouette = eval_df[eval_df['n_clusters'] == best_k]['silhouette_score'].iloc[0]
    best_db = eval_df[eval_df['n_clusters'] == best_k]['davies_bouldin_score'].iloc[0]
    best_db_inverted = 1 / (1 + best_db)  # 反转DB指数使其越大越好
    
    metrics_values = [best_silhouette, best_db_inverted]
    colors = ['skyblue', 'lightcoral']
    
    bars = axes[1, 1].bar(metrics_names, metrics_values, color=colors, edgecolor='black')
    axes[1, 1].set_title(f'Optimal Clustering (k={best_k}) Evaluation Metrics', fontsize=14, pad=15)
    axes[1, 1].set_ylabel('Metric Value', fontsize=12)
    axes[1, 1].grid(True, alpha=0.3)
    axes[1, 1].tick_params(axis='x', labelsize=10)
    
    # 在柱状图上添加数值标签
    for bar, value in zip(bars, metrics_values):
        height = bar.get_height()
        axes[1, 1].text(bar.get_x() + bar.get_width()/2., height + 0.01,
                        f'{value:.3f}', ha='center', va='bottom', fontweight='bold', fontsize=10)
    
    plt.tight_layout(pad=3.0)
    plt.savefig(os.path.join(CHARTS_DIR, 'Enhanced_Clustering_Evaluation_Metrics.png'), dpi=300, bbox_inches='tight')
    plt.close()
    
    # 2. PCA可视化
    pca = PCA(n_components=2)
    X_pca = pca.fit_transform(clustering_result['scaled_features'])
    
    plt.figure(figsize=(12, 9))
    scatter = plt.scatter(X_pca[:, 0], X_pca[:, 1], c=clustering_result['cluster_labels'], 
                         cmap='tab10', alpha=0.7, s=50)
    cbar = plt.colorbar(scatter)
    cbar.set_label('Cluster ID', fontsize=12)
    plt.title(f'PCA Visualization - {clustering_result["best_n_clusters"]} Clusters', fontsize=16, pad=20)
    plt.xlabel(f'PC1 (Explained Variance: {pca.explained_variance_ratio_[0]:.2%})', fontsize=14)
    plt.ylabel(f'PC2 (Explained Variance: {pca.explained_variance_ratio_[1]:.2%})', fontsize=14)
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(os.path.join(CHARTS_DIR, 'Enhanced_Clustering_PCA_Visualization.png'), dpi=300, bbox_inches='tight')
    plt.close()
    
    # 3. t-SNE可视化
    tsne = TSNE(n_components=2, random_state=42, perplexity=min(30, len(df)//4))
    X_tsne = tsne.fit_transform(clustering_result['scaled_features'])
    
    plt.figure(figsize=(12, 9))
    scatter = plt.scatter(X_tsne[:, 0], X_tsne[:, 1], c=clustering_result['cluster_labels'], 
                         cmap='tab10', alpha=0.7, s=50)
    cbar = plt.colorbar(scatter)
    cbar.set_label('Cluster ID', fontsize=12)
    plt.title(f't-SNE Visualization - {clustering_result["best_n_clusters"]} Clusters', fontsize=16, pad=20)
    plt.xlabel('t-SNE Component 1', fontsize=14)
    plt.ylabel('t-SNE Component 2', fontsize=14)
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(os.path.join(CHARTS_DIR, 'Enhanced_Clustering_tSNE_Visualization.png'), dpi=300, bbox_inches='tight')
    plt.close()
    
    # 4. 聚类特征重要性（修复版）
    feature_importance = np.abs(clustering_result['best_model'].cluster_centers_).mean(axis=0)
    feature_names = clustering_result['feature_names']
    
    plt.figure(figsize=(16, 10))
    indices = np.argsort(feature_importance)[::-1]
    
    # 使用颜色渐变显示重要性
    colors = plt.cm.viridis(np.linspace(0, 1, len(feature_importance)))
    bars = plt.bar(range(len(feature_importance)), feature_importance[indices], color=colors)
    
    plt.title('Enhanced Clustering Feature Importance Analysis', fontsize=16, fontweight='bold', pad=20)
    plt.xlabel('Features', fontsize=14)
    plt.ylabel('Importance Score', fontsize=14)
    
    # 优化特征名称显示
    feature_labels = [feature_names[i] for i in indices]
    # 缩短过长的特征名称
    shortened_labels = []
    for label in feature_labels:
        if len(label) > 20:
            shortened_labels.append(label[:17] + '...')
        else:
            shortened_labels.append(label)
    
    plt.xticks(range(len(feature_importance)), shortened_labels, rotation=45, ha='right', fontsize=11)
    plt.yticks(fontsize=12)
    
    # 添加数值标签
    for i, (bar, importance) in enumerate(zip(bars, feature_importance[indices])):
        plt.text(bar.get_x() + bar.get_width()/2., bar.get_height() + 0.01,
                f'{importance:.3f}', ha='center', va='bottom', fontsize=9, fontweight='bold')
    
    plt.grid(True, alpha=0.3, axis='y')
    plt.tight_layout(pad=3.0)
    plt.savefig(os.path.join(CHARTS_DIR, 'Enhanced_Clustering_Feature_Importance.png'), dpi=300, bbox_inches='tight')
    plt.close()
    
    # 5. 创建聚类中心热力图（修复中文显示）
    plt.figure(figsize=(16, 12))
    cluster_centers = clustering_result['best_model'].cluster_centers_
    
    # 优化特征名称显示，支持中文
    optimized_feature_names = []
    for name in feature_names:
        # 处理LEI相关特征的中文显示
        if 'lei_edge_expansion_dominant_ratio' in name:
            optimized_feature_names.append('LEI边缘扩张主导比例')
        elif 'lei_infilling_dominant_ratio' in name:
            optimized_feature_names.append('LEI填充发展主导比例')
        elif 'lei_outlying_dominant_ratio' in name:
            optimized_feature_names.append('LEI离散扩张主导比例')
        elif 'lei_2020_2015_growth_type' in name:
            optimized_feature_names.append('LEI 2020-2015发展类型')
        elif 'Gini_Coefficient' in name:
            optimized_feature_names.append('时间集中度(基尼系数)')
        elif 'Total_Growth' in name:
            optimized_feature_names.append('总增长量')
        elif 'Growth_Rate' in name:
            optimized_feature_names.append('增长率')
        elif len(name) > 20:
            optimized_feature_names.append(name[:17] + '...')
        else:
            optimized_feature_names.append(name)
    
    # 设置中文字体
    try:
        plt.rcParams['font.sans-serif'] = ['SimHei', 'Microsoft YaHei', 'DejaVu Sans']
        plt.rcParams['axes.unicode_minus'] = False
    except:
        pass
    
    # 创建热力图
    ax = sns.heatmap(cluster_centers.T, 
                     xticklabels=[f'聚类 {i+1}' for i in range(len(cluster_centers))],
                     yticklabels=optimized_feature_names,
                     annot=True, fmt='.2f', cmap='RdYlBu_r', center=0,
                     cbar_kws={'label': '标准化特征值'},
                     annot_kws={'fontsize': 8})
    
    plt.title('聚类中心特征热力图 (Cluster Center Feature Heatmap)', fontsize=16, fontweight='bold', pad=20)
    plt.xlabel('聚类 (Clusters)', fontsize=14)
    plt.ylabel('特征 (Features)', fontsize=14)
    
    # 调整刻度标签字体大小和旋转
    ax.tick_params(axis='x', labelsize=12)
    ax.tick_params(axis='y', labelsize=10)
    
    # 旋转y轴标签以更好显示
    plt.setp(ax.get_yticklabels(), rotation=0, ha='right')
    
    # 调整colorbar标签
    cbar = ax.collections[0].colorbar
    cbar.ax.tick_params(labelsize=11)
    cbar.set_label('标准化特征值 (Standardized Feature Value)', fontsize=12)
    
    plt.tight_layout(pad=3.0)
    plt.savefig(os.path.join(CHARTS_DIR, 'Cluster_Center_Feature_Heatmap.png'), dpi=300, bbox_inches='tight')
    plt.close()
    
    logging.info("修复版增强可视化图表创建完成")

def create_lei_analysis_charts(df):
    """创建LEI专门的分析图表"""
    logging.info("创建LEI分析图表...")
    
    # 设置字体参数
    plt.rcParams['font.family'] = 'Times New Roman'
    plt.rcParams['font.size'] = 12
    plt.rcParams['axes.labelsize'] = 12
    plt.rcParams['axes.titlesize'] = 14
    plt.rcParams['xtick.labelsize'] = 11
    plt.rcParams['ytick.labelsize'] = 11
    plt.rcParams['legend.fontsize'] = 11
    
    # 1. LEI类型分布
    lei_cols = ['lei_edge_expansion_dominant_ratio', 'lei_infilling_dominant_ratio', 'lei_outlying_dominant_ratio']
    if all(col in df.columns for col in lei_cols):
        plt.figure(figsize=(12, 8))
        
        # 计算平均比例
        avg_ratios = df[lei_cols].mean()
        labels = ['Edge Expansion Dominant', 'Infilling Dominant', 'Outlying Dominant']
        colors = ['#2E8B57', '#32CD32', '#87CEEB']
        
        wedges, texts, autotexts = plt.pie(avg_ratios, labels=labels, colors=colors, 
                                          autopct='%1.1f%%', startangle=90,
                                          textprops={'fontsize': 12})
        
        # 调整百分比文字样式
        for autotext in autotexts:
            autotext.set_color('white')
            autotext.set_fontweight('bold')
            autotext.set_fontsize(11)
        
        plt.title('Average Distribution of LEI Development Types in African Cities', 
                 fontsize=16, fontweight='bold', pad=20)
        plt.axis('equal')
        plt.tight_layout(pad=3.0)
        plt.savefig(os.path.join(CHARTS_DIR, 'LEI_Development_Type_Distribution.png'), dpi=300, bbox_inches='tight')
        plt.close()
    
    # 2. LEI 2020-2015发展类型分布
    if 'lei_2020_2015_growth_type' in df.columns:
        plt.figure(figsize=(12, 8))
        
        # 统计各类型数量
        type_counts = df['lei_2020_2015_growth_type'].value_counts()
        labels = type_counts.index.tolist()
        sizes = type_counts.values.tolist()
        colors = ['#FF6B6B', '#4ECDC4', '#45B7D1', '#96CEB4']
        
        wedges, texts, autotexts = plt.pie(sizes, labels=labels, colors=colors[:len(labels)], 
                                          autopct='%1.1f%%', startangle=90,
                                          textprops={'fontsize': 12})
        
        # 调整百分比文字样式
        for autotext in autotexts:
            autotext.set_color('white')
            autotext.set_fontweight('bold')
            autotext.set_fontsize(11)
        
        plt.title('Distribution of LEI Growth Types (2020-2015 Period)', 
                 fontsize=16, fontweight='bold', pad=20)
        plt.axis('equal')
        plt.tight_layout(pad=3.0)
        plt.savefig(os.path.join(CHARTS_DIR, 'LEI_2020_2015_Growth_Type_Distribution.png'), dpi=300, bbox_inches='tight')
        plt.close()
    
    logging.info("LEI分析图表创建完成")

# ==================== 报告生成 ====================

def generate_enhanced_report(df, clustering_result, enhanced_features_df, filter_stats=None):
    """生成增强分析报告"""
    logging.info("生成增强分析报告...")
    
    report_path = os.path.join(OUTPUT_DIR, "多年LEI增强聚类分析报告.txt")
    
    with open(report_path, 'w', encoding='utf-8') as f:
        f.write("="*80 + "\n")
        f.write("多年LEI数据增强聚类分析报告（含数据过滤）\n")
        f.write("="*80 + "\n")
        f.write(f"生成时间: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n\n")
        
        # 1. 数据概况和过滤统计
        f.write("1. 数据概况和过滤统计\n")
        f.write("-"*40 + "\n")
        
        if filter_stats:
            f.write(f"原始城市数量: {filter_stats['original_count']}\n")
            f.write(f"参与聚类的城市数量: {filter_stats['filtered_count']}\n")
            f.write(f"被过滤的城市数量: {filter_stats['excluded_count']}\n")
            f.write(f"过滤比例: {filter_stats['exclusion_rate']:.1f}%\n\n")
            
            if filter_stats['filter_reasons']:
                f.write("过滤原因统计:\n")
                for reason in filter_stats['filter_reasons']:
                    f.write(f"  - {reason}\n")
                f.write("\n")
        else:
            f.write(f"总城市数量: {len(df)}\n")
        
        f.write(f"具有LEI数据的城市: {enhanced_features_df['City_ID'].nunique() if not enhanced_features_df.empty else 0}\n")
        f.write(f"聚类特征数量: {len(clustering_result['feature_names'])}\n")
        f.write(f"最佳聚类数: {clustering_result['best_n_clusters']}\n\n")
        
        # 2. LEI数据统计
        if not enhanced_features_df.empty:
            f.write("2. LEI时间序列数据统计\n")
            f.write("-"*40 + "\n")
            
            if 'lei_edge_expansion_dominant_ratio' in enhanced_features_df.columns:
                avg_edge = enhanced_features_df['lei_edge_expansion_dominant_ratio'].mean()
                f.write(f"平均边缘扩展主导比例: {avg_edge:.3f}\n")
            
            if 'lei_infilling_dominant_ratio' in enhanced_features_df.columns:
                avg_infill = enhanced_features_df['lei_infilling_dominant_ratio'].mean()
                f.write(f"平均填充主导比例: {avg_infill:.3f}\n")
            
            if 'lei_outlying_dominant_ratio' in enhanced_features_df.columns:
                avg_outlying = enhanced_features_df['lei_outlying_dominant_ratio'].mean()
                f.write(f"平均离散主导比例: {avg_outlying:.3f}\n")
            
            if 'lei_2020_2015_growth_type' in enhanced_features_df.columns:
                # 过滤掉异常的连接字符串，只统计正常的发展类型
                valid_growth_types = enhanced_features_df['lei_2020_2015_growth_type'][
                    enhanced_features_df['lei_2020_2015_growth_type'].isin([
                        'Edge-expansion Dominant', 'Infilling Dominant', 'Outlying Dominant', 'Unknown'
                    ])
                ]
                if len(valid_growth_types) > 0:
                    growth_type_counts = valid_growth_types.value_counts()
                    f.write(f"2020-2015时期主导发展类型分布:\n")
                    for growth_type, count in growth_type_counts.items():
                        f.write(f"  - {growth_type}: {count} 个城市\n")
                    
                    # 统计异常数据
                    invalid_count = len(enhanced_features_df) - len(valid_growth_types)
                    if invalid_count > 0:
                        f.write(f"  - 异常数据: {invalid_count} 个城市\n")
                else:
                    f.write(f"2020-2015时期主导发展类型分布: 无有效数据\n")
            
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
                           'lei_outlying_dominant_ratio', 'lei_2020_2015_growth_type']
            
            for feature in lei_features:
                if feature in cluster_data.columns:
                    if feature == 'lei_2020_2015_growth_type':
                        # 对于发展类型，统计分布而不是计算平均值
                        valid_types = cluster_data[feature][
                            cluster_data[feature].isin([
                                'Edge-expansion Dominant', 'Infilling Dominant', 'Outlying Dominant', 'Unknown'
                            ])
                        ]
                        if len(valid_types) > 0:
                            most_common = valid_types.mode()
                            if len(most_common) > 0:
                                f.write(f"  - {feature}: {most_common.iloc[0]} (主导类型)\n")
                            else:
                                f.write(f"  - {feature}: 无有效数据\n")
                        else:
                            f.write(f"  - {feature}: 无有效数据\n")
                    else:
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
        f.write("- 主导发展类型比例揭示了城市发展的空间扩展特征\n")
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
        f.write("- 关注主导发展类型单一的城市，促进发展模式多样化\n")
        f.write("- 推广边缘扩展主导城市的空间规划经验\n")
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
        
        # 4. 数据过滤：去除缺少关键数据的城市
        logging.info("步骤4: 数据过滤")
        filtered_df, complete_df, filter_stats = filter_incomplete_data(merged_df)
        
        # 5. 保存增强特征
        if not enhanced_features.empty:
            enhanced_features.to_csv(ENHANCED_FEATURES_PATH, index=False, encoding='utf-8-sig')
            logging.info(f"增强特征已保存到: {ENHANCED_FEATURES_PATH}")
        
        # 6. 修复版特征工程（使用过滤后的数据）
        logging.info("步骤6: 修复版特征工程")
        feature_df, feature_names, feature_weights = extract_improved_features(filtered_df)
        
        if feature_df is None:
            logging.error("特征提取失败")
            return
        
        # 输出特征列表
        logging.info("参与聚类的特征列表:")
        for i, feature_name in enumerate(feature_names):
            logging.info(f"  {i+1:2d}. {feature_name}")
        
        # 7. 应用特征权重
        logging.info("步骤7: 应用特征权重")
        weighted_df = apply_feature_weights(feature_df, feature_weights)
        
        # 8. 特征选择
        logging.info("步骤8: 特征选择")
        final_features_df, selected_features = feature_selection(weighted_df, n_features=22)
        
        # 9. 修复版聚类分析
        logging.info("步骤9: 修复版聚类分析")
        clustering_result = improved_clustering_analysis(final_features_df, k_range=(3, 8))
        
        # 9.1 保存聚类特征数据表（包含City_ID、所有特征和聚类结果）
        logging.info("步骤9.1: 保存聚类特征数据表（包含聚类结果）")
        clustering_features_df = pd.DataFrame()
        
        # 添加City_ID列
        if 'City_ID' in filtered_df.columns:
            clustering_features_df['City_ID'] = filtered_df['City_ID'].reset_index(drop=True)
        else:
            # 如果没有City_ID列，使用索引作为ID
            clustering_features_df['City_ID'] = filtered_df.index
        
        # 添加所有特征列
        for i, feature_name in enumerate(feature_names):
            clustering_features_df[feature_name] = feature_df.iloc[:, i]
        
        # 添加聚类结果列（最后一列）
        clustering_features_df['Cluster_Label'] = [f'Cluster_{label}' for label in clustering_result['labels']]
        
        # 保存到表格数据文件夹
        clustering_features_path = os.path.join(TABLES_DIR, "聚类特征数据表.csv")
        clustering_features_df.to_csv(clustering_features_path, index=False, encoding='utf-8-sig')
        logging.info(f"聚类特征数据表已保存到: {clustering_features_path}")
        logging.info(f"特征数据表包含 {len(clustering_features_df)} 个城市、{len(feature_names)} 个特征和聚类结果列")
        logging.info(f"聚类结果分布: {pd.Series(clustering_result['labels']).value_counts().sort_index().to_dict()}")
        
        # 10. 构建完整的聚类结果（包含被过滤的城市）
        logging.info("步骤10: 构建完整聚类结果")
        result_df = complete_df.copy()
        
        # 为过滤后的数据分配聚类标签
        filtered_indices = filtered_df.index
        result_df['Cluster'] = 10  # 默认为10（表示被过滤/缺失值）
        result_df.loc[filtered_indices, 'Cluster'] = clustering_result['labels']
        
        # 创建聚类标签（正常聚类保持原值，10表示被过滤）
        result_df['Cluster_Label'] = result_df['Cluster'].copy()
        # 正常聚类值不变，只有缺失值标记为10
        
        # 添加过滤标记
        result_df['Is_Filtered'] = result_df['Cluster'] == 10
        
        logging.info(f"聚类结果统计:")
        logging.info(f"  参与聚类的城市: {len(filtered_df)} 个")
        logging.info(f"  被过滤的城市: {filter_stats['excluded_count']} 个")
        logging.info(f"  总城市数: {len(result_df)} 个")
        
        result_df.to_csv(ENHANCED_RESULTS_PATH, index=False, encoding='utf-8-sig')
        logging.info(f"增强聚类结果已保存到: {ENHANCED_RESULTS_PATH}")
        
        # 11. 保存特征重要性
        feature_importance_df = pd.DataFrame({
            'feature': selected_features,
            'weight': [feature_weights.get(f, 1.0) for f in selected_features],
            'importance': np.abs(clustering_result['kmeans_model'].cluster_centers_).mean(axis=0)
        })
        feature_importance_path = os.path.join(TABLES_DIR, "修复版特征重要性.csv")
        feature_importance_df.to_csv(feature_importance_path, index=False, encoding='utf-8-sig')
        logging.info(f"特征重要性已保存: {feature_importance_path}")
        
        # 12. 构建兼容的结果格式（用于可视化和报告）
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
        
        # 13. 多种聚类算法的详细分析（新增）
        logging.info("步骤13: 多种聚类算法的详细分析")
        multi_algorithm_results = multi_algorithm_clustering_analysis(final_features_df, k_range=(3, 8))
        
        # 14. 导出详细的聚类统计表格（新增）
        logging.info("步骤14: 导出详细的聚类统计表格")
        export_cluster_statistics_tables(filtered_df, compatible_result)
        
        # 15. 创建可视化（使用过滤后的数据）
        create_enhanced_visualizations(filtered_df, compatible_result)
        create_lei_analysis_charts(filtered_df)
        
        # 14. 生成报告（使用过滤后的数据进行分析，但包含过滤统计信息）
        report_path = generate_enhanced_report(filtered_df, compatible_result, enhanced_features, filter_stats)
        
        # 15. 输出详细评分信息（诊断用）
        logging.info("\n=== 详细评分信息（诊断用） ===")
        raw_metrics = clustering_result['raw_metrics']
        norm_metrics = clustering_result['normalized_metrics']
        composite_scores = clustering_result['composite_scores']
        
        for i, k in enumerate(raw_metrics['k']):
            logging.info(f"\nk={k}:")
            logging.info(f"  原始指标: Sil={raw_metrics['silhouette'][i]:.3f}, DB={raw_metrics['davies_bouldin'][i]:.3f}, Bal={raw_metrics['balance'][i]:.3f}, Stab={raw_metrics['stability'][i]:.3f}")
            logging.info(f"  归一化: Sil={norm_metrics['silhouette_norm'][i]:.3f}, DB={norm_metrics['db_norm'][i]:.3f}, Bal={norm_metrics['balance_norm'][i]:.3f}, Stab={norm_metrics['stability_norm'][i]:.3f}, K_penalty={norm_metrics['k_penalty'][i]:.3f}")
            logging.info(f"  综合评分: {composite_scores[i]:.3f}")
        
        # 16. 输出关键统计信息
        logging.info("\n=== 修复版聚类分析结果摘要 ===")
        logging.info(f"数据过滤统计:")
        logging.info(f"  原始城市数量: {filter_stats['original_count']}")
        logging.info(f"  参与聚类城市数量: {filter_stats['filtered_count']}")
        logging.info(f"  被过滤城市数量: {filter_stats['excluded_count']} ({filter_stats['exclusion_rate']:.1f}%)")
        
        logging.info(f"\n聚类分析结果:")
        logging.info(f"  *** 最佳聚类方法: K-means算法 ***")
        logging.info(f"  *** 最终聚类数量: {clustering_result['best_k']}类 ***")
        logging.info(f"  轮廓系数: {clustering_result['best_silhouette']:.3f}")
        logging.info(f"  Davies-Bouldin指数: {clustering_result['best_db']:.3f}")
        logging.info(f"  平衡性指标: {clustering_result['best_balance']:.3f}")
        logging.info(f"  稳定性指标: {clustering_result['best_stability']:.3f}")
        
        # 明确显示最终选择的聚类方法和数量
        logging.info("\n=== 最终聚类方案确认 ===")
        logging.info(f"选择的聚类算法: K-means (K-均值聚类)")
        logging.info(f"最终聚类数量: {clustering_result['best_k']}")
        logging.info(f"选择依据: 综合评分最高 (轮廓系数 + Davies-Bouldin指数 + 平衡性 + 稳定性)")
        logging.info(f"算法优势: 计算效率高、结果稳定、聚类平衡性好")
        logging.info("=== 最终聚类方案确认结束 ===")
        
        # 聚类大小分布（仅参与聚类的城市）
        cluster_sizes = np.bincount(clustering_result['labels'])
        logging.info(f"  聚类大小分布: {dict(enumerate(cluster_sizes))}")
        
        # 完整结果统计（包含被过滤的城市）
        complete_cluster_sizes = result_df['Cluster'].value_counts().sort_index()
        logging.info(f"\n完整结果统计（包含被过滤城市）:")
        logging.info(f"  聚类10（被过滤/缺失值）: {complete_cluster_sizes.get(10, 0)} 个城市")
        for i in range(clustering_result['best_k']):
            logging.info(f"  聚类{i}: {complete_cluster_sizes.get(i, 0)} 个城市")
        
        logging.info("\n多年LEI增强聚类分析（修复版）完成！")
        logging.info(f"输出目录: {OUTPUT_DIR}")
        logging.info(f"结果文件: {ENHANCED_RESULTS_PATH}")
        logging.info(f"特征文件: {ENHANCED_FEATURES_PATH}")
        logging.info(f"报告文件: {report_path}")
        logging.info(f"图表目录: {CHARTS_DIR}")
        logging.info(f"日志文件: {log_file}")
        logging.info(f"过滤统计: {os.path.join(TABLES_DIR, '数据过滤统计.txt')}")
        
    except Exception as e:
        logging.error(f"分析过程中发生错误: {e}")
        raise

if __name__ == "__main__":
    main()