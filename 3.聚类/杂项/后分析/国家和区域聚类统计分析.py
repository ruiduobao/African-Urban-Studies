# -*- coding: utf-8 -*-
"""
目的：分析城市聚类结果，按国家和区域统计各聚类的分布情况
功能：
1. 读取城市聚类结果CSV文件
2. 按国家统计各聚类的城市数量和比例
3. 按区域统计各聚类的城市数量和比例
4. 生成详细的统计表格并保存为CSV文件
5. 输出日志文件记录处理过程

作者：锐多宝 (ruiduobao)
日期：2025-01-17
版本：v1.0
"""

import os
import pandas as pd
import numpy as np
from datetime import datetime
import logging
import warnings
warnings.filterwarnings('ignore')

# ==================== 配置参数 ====================

# 输入文件路径
INPUT_FILE = r"F:\BaiduSyncdisk\论文\非洲城市发展和驱动力分析\代码\基于GISA不透水面分析_2025.07.16\3.聚类\表格数据\城市的最佳KMEANS聚类结果_对应国家和非洲分区.csv"

# 输出目录
OUTPUT_DIR = r"F:\BaiduSyncdisk\论文\非洲城市发展和驱动力分析\代码\基于GISA不透水面分析_2025.07.16\3.聚类\表格数据"

# 输出文件名
COUNTRY_OUTPUT_FILE = "国家聚类分布统计.csv"
REGION_OUTPUT_FILE = "区域聚类分布统计.csv"
LOG_FILE = "聚类统计分析日志.txt"

# ==================== 日志配置 ====================

def setup_logging():
    """
    设置日志记录系统
    
    返回:
        str: 日志文件路径
    """
    # 创建输出目录（如果不存在）
    os.makedirs(OUTPUT_DIR, exist_ok=True)
    
    # 设置日志文件路径
    log_file_path = os.path.join(OUTPUT_DIR, LOG_FILE)
    
    # 配置日志格式
    logging.basicConfig(
        level=logging.INFO,
        format='%(asctime)s - %(levelname)s - %(message)s',
        handlers=[
            logging.FileHandler(log_file_path, encoding='utf-8'),
            logging.StreamHandler()
        ]
    )
    
    return log_file_path

# ==================== 数据处理函数 ====================

def load_data(file_path):
    """
    加载CSV数据文件
    
    参数:
        file_path (str): CSV文件路径
    
    返回:
        pd.DataFrame: 加载的数据框，如果失败则返回None
    """
    try:
        # 检查文件是否存在
        if not os.path.exists(file_path):
            logging.error(f"文件不存在: {file_path}")
            return None
        
        # 读取CSV文件
        df = pd.read_csv(file_path, encoding='utf-8')
        logging.info(f"成功加载数据文件: {file_path}")
        logging.info(f"数据维度: {df.shape}")
        
        # 显示数据基本信息
        logging.info(f"数据列名: {list(df.columns)}")
        logging.info(f"前5行数据:\n{df.head()}")
        
        return df
        
    except Exception as e:
        logging.error(f"加载数据文件失败: {e}")
        return None

def validate_data(df):
    """
    验证数据完整性
    
    参数:
        df (pd.DataFrame): 输入数据框
    
    返回:
        bool: 数据是否有效
    """
    required_columns = ['City_ID', 'COUNTRY_ISO', 'COUNTRY', 'Region', '最优_kmeans_聚类']
    
    # 检查必需列是否存在
    missing_columns = [col for col in required_columns if col not in df.columns]
    if missing_columns:
        logging.error(f"缺少必需的列: {missing_columns}")
        return False
    
    # 检查数据是否为空
    if df.empty:
        logging.error("数据框为空")
        return False
    
    # 检查关键列的缺失值
    for col in ['COUNTRY', 'Region', '最优_kmeans_聚类']:
        missing_count = df[col].isnull().sum()
        if missing_count > 0:
            logging.warning(f"列 '{col}' 有 {missing_count} 个缺失值")
    
    # 显示聚类分布
    cluster_dist = df['最优_kmeans_聚类'].value_counts().sort_index()
    logging.info(f"聚类分布:\n{cluster_dist}")
    
    # 显示国家和区域数量
    logging.info(f"国家数量: {df['COUNTRY'].nunique()}")
    logging.info(f"区域数量: {df['Region'].nunique()}")
    
    return True

def calculate_country_statistics(df):
    """
    计算各国家的聚类分布统计
    
    参数:
        df (pd.DataFrame): 输入数据框
    
    返回:
        pd.DataFrame: 国家聚类统计表
    """
    logging.info("开始计算国家聚类分布统计...")
    
    # 去除缺失值
    df_clean = df.dropna(subset=['COUNTRY', '最优_kmeans_聚类'])
    
    # 获取所有聚类类型
    all_clusters = sorted(df_clean['最优_kmeans_聚类'].unique())
    logging.info(f"聚类类型: {all_clusters}")
    
    # 按国家分组统计
    country_stats = []
    
    for country in df_clean['COUNTRY'].unique():
        # 筛选该国家的数据
        country_data = df_clean[df_clean['COUNTRY'] == country]
        total_cities = len(country_data)
        
        # 获取该国家的ISO代码和区域信息
        country_iso = country_data['COUNTRY_ISO'].iloc[0] if 'COUNTRY_ISO' in country_data.columns else 'N/A'
        regions = country_data['Region'].dropna().unique()  # 去除NaN值
        regions = [str(r) for r in regions if pd.notna(r)]  # 确保都是字符串且非空
        region_str = ', '.join(regions) if len(regions) <= 3 else f"{', '.join(regions[:3])}等{len(regions)}个区域" if len(regions) > 0 else 'N/A'
        
        # 统计各聚类的数量
        cluster_counts = country_data['最优_kmeans_聚类'].value_counts()
        
        # 创建统计记录
        stats_record = {
            '国家': country,
            '国家代码': country_iso,
            '所属区域': region_str,
            '城市总数': total_cities
        }
        
        # 添加各聚类的数量和比例
        for cluster in all_clusters:
            count = cluster_counts.get(cluster, 0)
            percentage = (count / total_cities) * 100 if total_cities > 0 else 0
            
            stats_record[f'聚类{cluster}_数量'] = count
            stats_record[f'聚类{cluster}_比例(%)'] = round(percentage, 2)
        
        # 计算主导聚类
        if len(cluster_counts) > 0:
            dominant_cluster = cluster_counts.idxmax()
            dominant_count = cluster_counts.max()
            dominant_percentage = (dominant_count / total_cities) * 100
        else:
            dominant_cluster = 'N/A'
            dominant_percentage = 0
        
        stats_record['主导聚类'] = dominant_cluster
        stats_record['主导聚类比例(%)'] = round(dominant_percentage, 2)
        
        country_stats.append(stats_record)
    
    # 创建结果数据框
    result_df = pd.DataFrame(country_stats)
    
    # 按城市总数降序排列
    result_df = result_df.sort_values('城市总数', ascending=False).reset_index(drop=True)
    
    logging.info(f"完成国家统计，共 {len(result_df)} 个国家")
    
    return result_df

def calculate_region_statistics(df):
    """
    计算各区域的聚类分布统计
    
    参数:
        df (pd.DataFrame): 输入数据框
    
    返回:
        pd.DataFrame: 区域聚类统计表
    """
    logging.info("开始计算区域聚类分布统计...")
    
    # 去除缺失值
    df_clean = df.dropna(subset=['Region', '最优_kmeans_聚类'])
    
    # 获取所有聚类类型
    all_clusters = sorted(df_clean['最优_kmeans_聚类'].unique())
    
    # 按区域分组统计
    region_stats = []
    
    for region in df_clean['Region'].unique():
        # 筛选该区域的数据
        region_data = df_clean[df_clean['Region'] == region]
        total_cities = len(region_data)
        
        # 获取该区域包含的国家
        countries = region_data['COUNTRY'].dropna().unique()  # 去除NaN值
        countries = [str(c) for c in countries if pd.notna(c)]  # 确保都是字符串且非空
        country_count = len(countries)
        country_str = ', '.join(countries) if len(countries) <= 5 else f"{', '.join(countries[:5])}等{len(countries)}个国家" if len(countries) > 0 else 'N/A'
        
        # 统计各聚类的数量
        cluster_counts = region_data['最优_kmeans_聚类'].value_counts()
        
        # 创建统计记录
        stats_record = {
            '区域': region,
            '国家数量': country_count,
            '包含国家': country_str,
            '城市总数': total_cities
        }
        
        # 添加各聚类的数量和比例
        for cluster in all_clusters:
            count = cluster_counts.get(cluster, 0)
            percentage = (count / total_cities) * 100 if total_cities > 0 else 0
            
            stats_record[f'聚类{cluster}_数量'] = count
            stats_record[f'聚类{cluster}_比例(%)'] = round(percentage, 2)
        
        # 计算主导聚类
        if len(cluster_counts) > 0:
            dominant_cluster = cluster_counts.idxmax()
            dominant_count = cluster_counts.max()
            dominant_percentage = (dominant_count / total_cities) * 100
        else:
            dominant_cluster = 'N/A'
            dominant_percentage = 0
        
        stats_record['主导聚类'] = dominant_cluster
        stats_record['主导聚类比例(%)'] = round(dominant_percentage, 2)
        
        region_stats.append(stats_record)
    
    # 创建结果数据框
    result_df = pd.DataFrame(region_stats)
    
    # 按城市总数降序排列
    result_df = result_df.sort_values('城市总数', ascending=False).reset_index(drop=True)
    
    logging.info(f"完成区域统计，共 {len(result_df)} 个区域")
    
    return result_df

def save_statistics(country_df, region_df, output_dir):
    """
    保存统计结果到CSV文件
    
    参数:
        country_df (pd.DataFrame): 国家统计表
        region_df (pd.DataFrame): 区域统计表
        output_dir (str): 输出目录
    """
    try:
        # 确保输出目录存在
        os.makedirs(output_dir, exist_ok=True)
        
        # 保存国家统计表
        country_file_path = os.path.join(output_dir, COUNTRY_OUTPUT_FILE)
        country_df.to_csv(country_file_path, index=False, encoding='utf-8-sig')
        logging.info(f"国家统计表已保存到: {country_file_path}")
        
        # 保存区域统计表
        region_file_path = os.path.join(output_dir, REGION_OUTPUT_FILE)
        region_df.to_csv(region_file_path, index=False, encoding='utf-8-sig')
        logging.info(f"区域统计表已保存到: {region_file_path}")
        
        # 显示保存的文件信息
        logging.info(f"国家统计表维度: {country_df.shape}")
        logging.info(f"区域统计表维度: {region_df.shape}")
        
    except Exception as e:
        logging.error(f"保存文件时出错: {e}")
        raise

def print_summary(country_df, region_df):
    """
    打印统计结果摘要
    
    参数:
        country_df (pd.DataFrame): 国家统计表
        region_df (pd.DataFrame): 区域统计表
    """
    logging.info("\n=== 统计结果摘要 ===")
    
    # 国家统计摘要
    logging.info("\n--- 国家统计 ---")
    logging.info(f"总国家数: {len(country_df)}")
    logging.info(f"总城市数: {country_df['城市总数'].sum()}")
    logging.info(f"平均每国城市数: {country_df['城市总数'].mean():.1f}")
    
    # 显示城市数量最多的前5个国家
    top5_countries = country_df.head(5)
    logging.info("\n城市数量最多的前5个国家:")
    for _, row in top5_countries.iterrows():
        logging.info(f"  {row['国家']}: {row['城市总数']} 个城市 (主导聚类: {row['主导聚类']})")
    
    # 区域统计摘要
    logging.info("\n--- 区域统计 ---")
    logging.info(f"总区域数: {len(region_df)}")
    logging.info(f"总城市数: {region_df['城市总数'].sum()}")
    logging.info(f"平均每区域城市数: {region_df['城市总数'].mean():.1f}")
    
    # 显示城市数量最多的前5个区域
    top5_regions = region_df.head(5)
    logging.info("\n城市数量最多的前5个区域:")
    for _, row in top5_regions.iterrows():
        logging.info(f"  {row['区域']}: {row['城市总数']} 个城市 (主导聚类: {row['主导聚类']})")

# ==================== 主函数 ====================

def main():
    """
    主函数：执行完整的聚类统计分析流程
    """
    # 设置日志
    log_file = setup_logging()
    
    logging.info("=" * 60)
    logging.info("非洲城市聚类分析 - 国家和区域统计")
    logging.info("=" * 60)
    logging.info(f"开始时间: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    logging.info(f"日志文件: {log_file}")
    
    try:
        # 1. 加载数据
        logging.info("\n步骤1: 加载数据")
        df = load_data(INPUT_FILE)
        if df is None:
            logging.error("数据加载失败，程序终止")
            return
        
        # 2. 验证数据
        logging.info("\n步骤2: 验证数据")
        if not validate_data(df):
            logging.error("数据验证失败，程序终止")
            return
        
        # 3. 计算国家统计
        logging.info("\n步骤3: 计算国家聚类统计")
        country_stats_df = calculate_country_statistics(df)
        
        # 4. 计算区域统计
        logging.info("\n步骤4: 计算区域聚类统计")
        region_stats_df = calculate_region_statistics(df)
        
        # 5. 保存结果
        logging.info("\n步骤5: 保存统计结果")
        save_statistics(country_stats_df, region_stats_df, OUTPUT_DIR)
        
        # 6. 打印摘要
        print_summary(country_stats_df, region_stats_df)
        
        logging.info(f"\n程序执行完成! 结束时间: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
        logging.info(f"输出文件保存在: {OUTPUT_DIR}")
        
    except Exception as e:
        logging.error(f"程序执行过程中出现错误: {e}")
        raise

if __name__ == "__main__":
    main()