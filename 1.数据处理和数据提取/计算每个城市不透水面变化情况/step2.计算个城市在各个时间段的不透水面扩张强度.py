# 计算1978-1972；1985-1978；1990-1985；1995-1990；直到2020-2015的扩张强度
# 输入F:\BaiduSyncdisk\论文\非洲城市发展和驱动力分析\数据\处理结果\GASA_新的统计_2025.07.16\城市不透水面统计结果\imperv_pixels_stats_1972_2021.csv
# 输出imperv_pixels_stats_1972_2020_扩张强度.csv

# -*- coding: utf-8 -*-
"""
目的：计算每个城市在不同时间段的不透水面扩张强度指数
功能：
1. 读取step1生成的城市不透水面像素统计结果
2. 根据公式 I = (Sb - Sa) / (T × Sa) × 100% 计算扩张强度
3. 计算多个时间段的扩张强度：1978-1972, 1985-1978, 1990-1985, 1995-1990, 2000-1995, 2005-2000, 2010-2005, 2015-2010, 2020-2015
4. 输出包含扩张强度的CSV文件

公式说明：
- I: 不透水面扩张强度指数 (%/年)
- Sb: 截止年份不透水面占地面积 (像素数)
- Sa: 基准年份不透水面占地面积 (像素数)
- T: 时间间隔 (年)

输入数据：imperv_pixels_stats_1972_2021.csv
输出数据：imperv_pixels_stats_1972_2020_扩张强度.csv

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
import warnings
warnings.filterwarnings('ignore')

# ==================== 配置参数 ====================

# 输入文件路径配置
INPUT_CSV_PATH = r"F:\BaiduSyncdisk\论文\非洲城市发展和驱动力分析\数据\处理结果\GASA_新的统计_2025.07.16\城市不透水面统计结果\imperv_pixels_stats_1972_2021.csv"

# 输出文件路径配置
OUTPUT_DIR = r"f:\BaiduSyncdisk\论文\非洲城市发展和驱动力分析\代码\基于GISA不透水面分析_2025.07.16\1.数据处理和数据提取\计算每个城市不透水面变化情况"
OUTPUT_CSV_PATH = os.path.join(OUTPUT_DIR, "imperv_pixels_stats_1972_2020_扩张强度.csv")
LOG_DIR = os.path.join(OUTPUT_DIR, "logs")

# 时间段配置 - 定义需要计算扩张强度的时间段
TIME_PERIODS = [
    (1972, 1978),  # 1978-1972
    (1978, 1985),  # 1985-1978
    (1985, 1990),  # 1990-1985
    (1990, 1995),  # 1995-1990
    (1995, 2000),  # 2000-1995
    (2000, 2005),  # 2005-2000
    (2005, 2010),  # 2010-2005
    (2010, 2015),  # 2015-2010
    (2015, 2020),  # 2020-2015
]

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
    log_file = os.path.join(LOG_DIR, f"expansion_intensity_{timestamp}.log")
    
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

# ==================== 核心处理函数 ====================

def calculate_expansion_intensity(sa, sb, t):
    """
    计算不透水面扩张强度指数
    
    参数:
        sa (float): 基准年份不透水面像素数
        sb (float): 截止年份不透水面像素数
        t (int): 时间间隔（年）
    
    返回:
        float: 扩张强度指数 (%/年)
    """
    # 避免除零错误
    if sa == 0 or t == 0:
        return 0.0
    
    # 计算扩张强度：I = (Sb - Sa) / (T × Sa) × 100%
    intensity = ((sb - sa) / (t * sa)) * 100
    
    return intensity

def load_and_validate_data(input_path):
    """
    加载并验证输入数据
    
    参数:
        input_path (str): 输入CSV文件路径
    
    返回:
        pd.DataFrame: 验证后的数据框
    """
    # 检查文件是否存在
    if not os.path.exists(input_path):
        raise FileNotFoundError(f"输入文件不存在: {input_path}")
    
    # 读取CSV文件
    logging.info(f"读取输入文件: {input_path}")
    df = pd.read_csv(input_path)
    
    # 验证必要的列是否存在
    required_columns = ['City_ID', 'Total_Pixels']
    
    # 检查年份列
    year_columns = []
    for start_year, end_year in TIME_PERIODS:
        start_col = f'Imperv_Pixels_{start_year}'
        end_col = f'Imperv_Pixels_{end_year}'
        
        if start_col not in df.columns:
            logging.warning(f"缺少列: {start_col}")
        else:
            year_columns.append(start_col)
            
        if end_col not in df.columns:
            logging.warning(f"缺少列: {end_col}")
        else:
            year_columns.append(end_col)
    
    # 去重年份列
    year_columns = list(set(year_columns))
    
    # 验证必要列
    missing_columns = [col for col in required_columns if col not in df.columns]
    if missing_columns:
        raise ValueError(f"缺少必要的列: {missing_columns}")
    
    logging.info(f"数据验证完成，共 {len(df)} 个城市，{len(year_columns)} 个年份列")
    
    return df

def calculate_all_expansion_intensities(df):
    """
    计算所有时间段的扩张强度
    
    参数:
        df (pd.DataFrame): 输入数据框
    
    返回:
        pd.DataFrame: 包含扩张强度的数据框
    """
    # 复制原始数据框
    result_df = df.copy()
    
    logging.info("开始计算扩张强度...")
    
    # 为每个时间段计算扩张强度
    for start_year, end_year in TIME_PERIODS:
        start_col = f'Imperv_Pixels_{start_year}'
        end_col = f'Imperv_Pixels_{end_year}'
        intensity_col = f'Expansion_Intensity_{start_year}_{end_year}'
        
        # 检查列是否存在
        if start_col not in df.columns or end_col not in df.columns:
            logging.warning(f"跳过时间段 {start_year}-{end_year}，缺少必要的数据列")
            continue
        
        # 计算时间间隔
        time_interval = end_year - start_year
        
        # 计算扩张强度
        logging.info(f"计算时间段 {start_year}-{end_year} 的扩张强度 (间隔: {time_interval}年)")
        
        intensities = []
        for idx, row in df.iterrows():
            sa = row[start_col]  # 基准年份不透水面像素数
            sb = row[end_col]    # 截止年份不透水面像素数
            
            intensity = calculate_expansion_intensity(sa, sb, time_interval)
            intensities.append(intensity)
        
        # 添加到结果数据框
        result_df[intensity_col] = intensities
        
        # 统计该时间段的扩张强度
        valid_intensities = [i for i in intensities if not np.isnan(i) and np.isfinite(i)]
        if valid_intensities:
            avg_intensity = np.mean(valid_intensities)
            max_intensity = np.max(valid_intensities)
            min_intensity = np.min(valid_intensities)
            
            logging.info(f"  时间段 {start_year}-{end_year}: 平均={avg_intensity:.4f}%/年, 最大={max_intensity:.4f}%/年, 最小={min_intensity:.4f}%/年")
        else:
            logging.warning(f"  时间段 {start_year}-{end_year}: 无有效数据")
    
    return result_df

def add_summary_statistics(df):
    """
    添加汇总统计信息
    
    参数:
        df (pd.DataFrame): 包含扩张强度的数据框
    
    返回:
        pd.DataFrame: 包含汇总统计的数据框
    """
    result_df = df.copy()
    
    # 获取所有扩张强度列
    intensity_columns = [col for col in df.columns if col.startswith('Expansion_Intensity_')]
    
    if not intensity_columns:
        logging.warning("没有找到扩张强度列，跳过汇总统计")
        return result_df
    
    logging.info("计算汇总统计信息...")
    
    # 计算平均扩张强度
    result_df['Avg_Expansion_Intensity'] = df[intensity_columns].mean(axis=1)
    
    # 计算最大扩张强度
    result_df['Max_Expansion_Intensity'] = df[intensity_columns].max(axis=1)
    
    # 计算最小扩张强度
    result_df['Min_Expansion_Intensity'] = df[intensity_columns].min(axis=1)
    
    # 计算扩张强度标准差
    result_df['Std_Expansion_Intensity'] = df[intensity_columns].std(axis=1)
    
    # 找到最大扩张强度对应的时间段
    max_intensity_periods = []
    for idx, row in df.iterrows():
        max_val = row[intensity_columns].max()
        if pd.isna(max_val):
            max_intensity_periods.append('N/A')
        else:
            max_col = row[intensity_columns].idxmax()
            # 从列名中提取时间段
            period = max_col.replace('Expansion_Intensity_', '')
            max_intensity_periods.append(period)
    
    result_df['Max_Intensity_Period'] = max_intensity_periods
    
    # 计算总体扩张强度（1972-2020）
    if 'Imperv_Pixels_1972' in df.columns and 'Imperv_Pixels_2020' in df.columns:
        total_intensities = []
        for idx, row in df.iterrows():
            sa = row['Imperv_Pixels_1972']
            sb = row['Imperv_Pixels_2020']
            total_intensity = calculate_expansion_intensity(sa, sb, 2020 - 1972)
            total_intensities.append(total_intensity)
        
        result_df['Total_Expansion_Intensity_1972_2020'] = total_intensities
        logging.info("添加了总体扩张强度 (1972-2020)")
    
    return result_df

def save_results(df, output_path):
    """
    保存结果到CSV文件
    
    参数:
        df (pd.DataFrame): 结果数据框
        output_path (str): 输出文件路径
    """
    # 创建输出目录
    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    
    # 保存到CSV
    df.to_csv(output_path, index=False, encoding='utf-8-sig')
    logging.info(f"结果已保存到: {output_path}")
    
    # 输出文件统计信息
    file_size = os.path.getsize(output_path) / (1024 * 1024)  # MB
    logging.info(f"输出文件大小: {file_size:.2f} MB")
    logging.info(f"输出数据维度: {df.shape[0]} 行 × {df.shape[1]} 列")

def generate_summary_report(df):
    """
    生成汇总报告
    
    参数:
        df (pd.DataFrame): 结果数据框
    """
    logging.info("\n" + "="*60)
    logging.info("扩张强度计算汇总报告")
    logging.info("="*60)
    
    # 基本统计
    logging.info(f"处理城市数量: {len(df)}")
    
    # 扩张强度列统计
    intensity_columns = [col for col in df.columns if col.startswith('Expansion_Intensity_')]
    logging.info(f"计算的时间段数量: {len(intensity_columns)}")
    
    # 各时间段扩张强度统计
    for col in intensity_columns:
        period = col.replace('Expansion_Intensity_', '')
        valid_data = df[col].dropna()
        if len(valid_data) > 0:
            logging.info(f"时间段 {period}: 平均={valid_data.mean():.4f}%/年, 标准差={valid_data.std():.4f}%/年")
    
    # 总体扩张强度统计
    if 'Total_Expansion_Intensity_1972_2020' in df.columns:
        total_valid = df['Total_Expansion_Intensity_1972_2020'].dropna()
        if len(total_valid) > 0:
            logging.info(f"总体扩张强度 (1972-2020): 平均={total_valid.mean():.4f}%/年, 标准差={total_valid.std():.4f}%/年")
    
    # 汇总统计
    if 'Avg_Expansion_Intensity' in df.columns:
        avg_valid = df['Avg_Expansion_Intensity'].dropna()
        if len(avg_valid) > 0:
            logging.info(f"城市平均扩张强度: 均值={avg_valid.mean():.4f}%/年, 标准差={avg_valid.std():.4f}%/年")
    
    logging.info("="*60)

# ==================== 主程序 ====================

def main():
    """
    主函数：执行不透水面扩张强度计算
    """
    # 设置日志
    log_file = setup_logging()
    logging.info("="*80)
    logging.info("计算城市不透水面扩张强度指数")
    logging.info("="*80)
    logging.info(f"日志文件: {log_file}")
    
    # 创建输出目录
    os.makedirs(OUTPUT_DIR, exist_ok=True)
    
    try:
        # 1. 加载和验证数据
        logging.info("步骤1: 加载和验证输入数据...")
        df = load_and_validate_data(INPUT_CSV_PATH)
        
        # 2. 计算扩张强度
        logging.info("步骤2: 计算各时间段扩张强度...")
        start_time = time.time()
        result_df = calculate_all_expansion_intensities(df)
        
        # 3. 添加汇总统计
        logging.info("步骤3: 计算汇总统计信息...")
        result_df = add_summary_statistics(result_df)
        
        # 4. 保存结果
        logging.info("步骤4: 保存计算结果...")
        save_results(result_df, OUTPUT_CSV_PATH)
        
        # 5. 生成汇总报告
        generate_summary_report(result_df)
        
        # 6. 输出总结
        elapsed_time = time.time() - start_time
        logging.info(f"\n=== 处理完成 ===")
        logging.info(f"总耗时: {elapsed_time:.2f}秒")
        logging.info(f"输出文件: {OUTPUT_CSV_PATH}")
        logging.info(f"日志文件: {log_file}")
        
    except Exception as e:
        logging.error(f"处理过程中发生错误: {e}")
        import traceback
        logging.error(traceback.format_exc())
        sys.exit(1)

if __name__ == "__main__":
    main()