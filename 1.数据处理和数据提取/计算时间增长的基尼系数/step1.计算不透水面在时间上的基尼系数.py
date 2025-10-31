# -*- coding: utf-8 -*-
"""
目的：计算每个城市不透水面在时间上的基尼系数
功能：
1. 读取城市不透水面扩张强度统计结果
2. 根据基尼系数公式计算城市扩张的时间集中度
3. 基尼系数接近1表示扩张高度集中于某些年份（爆发式增长）
4. 基尼系数接近0表示扩张均匀分布（平稳增长）

基尼系数公式：
G = Σ(i=1 to n)Σ(j=1 to n)|yi - yj| / (2n²ȳ)
其中：
- yi为第i年的扩张面积（不透水面像素增量）
- n为年份数
- ȳ为年平均扩张面积

输入数据：imperv_pixels_stats_1972_2020_扩张强度.csv
输出数据：imperv_pixels_stats_with_gini_coefficient.csv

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
from matplotlib.font_manager import FontProperties
import warnings
warnings.filterwarnings('ignore')

# ==================== 配置参数 ====================

# 输入文件路径配置
INPUT_CSV_PATH = r"F:\BaiduSyncdisk\论文\非洲城市发展和驱动力分析\数据\处理结果\GASA_新的统计_2025.07.16\城市不透水面统计结果\imperv_pixels_stats_1972_2020_扩张强度.csv"

# 输出文件路径配置
OUTPUT_DIR = r"F:\BaiduSyncdisk\论文\非洲城市发展和驱动力分析\数据\处理结果\GASA_新的统计_2025.07.16\城市不透水面统计结果"
OUTPUT_CSV_PATH = os.path.join(OUTPUT_DIR, "imperv_pixels_stats_with_gini_coefficient.csv")
LOG_DIR = os.path.join(OUTPUT_DIR, "logs")

# 年份列表配置（根据GISA数据的年份）
YEAR_LIST = [1972, 1978, 1985, 1986, 1987, 1988, 1989, 1990, 1991, 1992, 1993, 1994, 1995, 1996, 1997, 1998, 1999, 2000, 2001, 2002, 2003, 2004, 2005, 2006, 2007, 2008, 2009, 2010, 2011, 2012, 2013, 2014, 2015, 2016, 2017, 2018, 2019, 2020]

# 设置中文字体用于可视化
try:
    font = FontProperties(fname=r"C:\Windows\Fonts\simhei.ttf", size=12)
except FileNotFoundError:
    print("警告: 未找到 SimHei 字体。可视化标签可能无法正确显示中文字符。")
    font = FontProperties(size=12)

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
    log_file = os.path.join(LOG_DIR, f"gini_coefficient_{timestamp}.log")
    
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

def calculate_gini_coefficient(expansion_values):
    """
    根据基尼系数公式计算时间集中度
    
    公式：G = Σ(i=1 to n)Σ(j=1 to n)|yi - yj| / (2n²ȳ)
    
    参数:
        expansion_values (list or np.array): 各年份的扩张面积（像素增量）
        
    返回:
        float: 基尼系数，介于0和1之间
    """
    if not isinstance(expansion_values, np.ndarray):
        expansion_values = np.array(expansion_values)
    
    # 过滤掉负值和NaN值
    expansion_values = expansion_values[~np.isnan(expansion_values)]
    expansion_values = expansion_values[expansion_values >= 0]
    
    # 如果没有有效数据或所有值都为0，返回0
    if len(expansion_values) <= 1 or expansion_values.sum() == 0:
        return 0.0
    
    n = len(expansion_values)
    mean_expansion = expansion_values.mean()
    
    # 如果平均值为0，返回0
    if mean_expansion == 0:
        return 0.0
    
    # 计算基尼系数：G = Σ(i=1 to n)Σ(j=1 to n)|yi - yj| / (2n²ȳ)
    total_diff = 0.0
    for i in range(n):
        for j in range(n):
            total_diff += abs(expansion_values[i] - expansion_values[j])
    
    gini = total_diff / (2 * n * n * mean_expansion)
    
    return gini

def calculate_yearly_expansion(row, year_list):
    """
    计算每年的不透水面扩张量（像素增量）
    
    参数:
        row (pd.Series): DataFrame中的一行数据
        year_list (list): 年份列表
        
    返回:
        list: 每年的扩张量列表
    """
    expansion_values = []
    
    for i in range(1, len(year_list)):
        prev_year = year_list[i-1]
        curr_year = year_list[i]
        
        prev_col = f'Imperv_Pixels_{prev_year}'
        curr_col = f'Imperv_Pixels_{curr_year}'
        
        # 检查列是否存在
        if prev_col in row.index and curr_col in row.index:
            prev_pixels = row[prev_col] if not pd.isna(row[prev_col]) else 0
            curr_pixels = row[curr_col] if not pd.isna(row[curr_col]) else 0
            
            # 计算年度增量（确保非负）
            yearly_expansion = max(0, curr_pixels - prev_pixels)
            expansion_values.append(yearly_expansion)
        else:
            # 如果缺少数据，用0填充
            expansion_values.append(0)
    
    return expansion_values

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
    missing_columns = [col for col in required_columns if col not in df.columns]
    if missing_columns:
        raise ValueError(f"缺少必要的列: {missing_columns}")
    
    # 检查年份列
    year_columns = [f'Imperv_Pixels_{year}' for year in YEAR_LIST]
    existing_year_columns = [col for col in year_columns if col in df.columns]
    
    logging.info(f"数据验证完成，共 {len(df)} 个城市，{len(existing_year_columns)} 个年份列")
    
    return df

def calculate_all_gini_coefficients(df):
    """
    计算所有城市的基尼系数
    
    参数:
        df (pd.DataFrame): 输入数据框
    
    返回:
        pd.DataFrame: 包含基尼系数的数据框
    """
    # 复制原始数据框
    result_df = df.copy()
    
    logging.info("开始计算基尼系数...")
    
    gini_coefficients = []
    expansion_stats = []
    
    for idx, row in df.iterrows():
        if (idx + 1) % 1000 == 0:
            logging.info(f"处理进度: {idx + 1}/{len(df)} ({(idx + 1)/len(df)*100:.1f}%)")
        
        # 计算年度扩张量
        yearly_expansions = calculate_yearly_expansion(row, YEAR_LIST)
        
        # 计算基尼系数
        gini = calculate_gini_coefficient(yearly_expansions)
        gini_coefficients.append(gini)
        
        # 统计扩张信息
        total_expansion = sum(yearly_expansions)
        max_expansion = max(yearly_expansions) if yearly_expansions else 0
        expansion_stats.append({
            'Total_Expansion': total_expansion,
            'Max_Annual_Expansion': max_expansion,
            'Avg_Annual_Expansion': total_expansion / len(yearly_expansions) if yearly_expansions else 0,
            'Expansion_Years': sum(1 for x in yearly_expansions if x > 0)
        })
    
    # 添加基尼系数到结果数据框
    result_df['Gini_Coefficient'] = gini_coefficients
    
    # 添加扩张统计信息
    for key in expansion_stats[0].keys():
        result_df[key] = [stat[key] for stat in expansion_stats]
    
    logging.info("基尼系数计算完成")
    
    return result_df

def generate_visualizations(df, output_dir):
    """
    生成可视化图表
    
    参数:
        df (pd.DataFrame): 包含基尼系数的数据框
        output_dir (str): 输出目录
    """
    logging.info("生成可视化图表...")
    
    # 创建图表目录
    chart_dir = os.path.join(output_dir, "charts")
    os.makedirs(chart_dir, exist_ok=True)
    
    # 1. 基尼系数分布直方图
    plt.figure(figsize=(12, 8))
    plt.subplot(2, 2, 1)
    sns.histplot(df['Gini_Coefficient'], kde=True, bins=50)
    plt.title('基尼系数分布', fontproperties=font)
    plt.xlabel('基尼系数', fontproperties=font)
    plt.ylabel('城市数量', fontproperties=font)
    plt.grid(True, linestyle='--', alpha=0.7)
    
    # 2. 基尼系数箱线图
    plt.subplot(2, 2, 2)
    sns.boxplot(y=df['Gini_Coefficient'])
    plt.title('基尼系数箱线图', fontproperties=font)
    plt.ylabel('基尼系数', fontproperties=font)
    plt.grid(True, linestyle='--', alpha=0.7)
    
    # 3. 基尼系数与总扩张量的关系
    plt.subplot(2, 2, 3)
    plt.scatter(df['Total_Expansion'], df['Gini_Coefficient'], alpha=0.6)
    plt.xlabel('总扩张量（像素）', fontproperties=font)
    plt.ylabel('基尼系数', fontproperties=font)
    plt.title('基尼系数与总扩张量关系', fontproperties=font)
    plt.grid(True, linestyle='--', alpha=0.7)
    
    # 4. 基尼系数与扩张年数的关系
    plt.subplot(2, 2, 4)
    plt.scatter(df['Expansion_Years'], df['Gini_Coefficient'], alpha=0.6)
    plt.xlabel('扩张年数', fontproperties=font)
    plt.ylabel('基尼系数', fontproperties=font)
    plt.title('基尼系数与扩张年数关系', fontproperties=font)
    plt.grid(True, linestyle='--', alpha=0.7)
    
    plt.tight_layout()
    
    # 保存图表
    chart_path = os.path.join(chart_dir, "gini_coefficient_analysis.png")
    plt.savefig(chart_path, dpi=300, bbox_inches='tight')
    logging.info(f"可视化图表已保存到: {chart_path}")
    plt.close()
    
    # 5. 基尼系数分类分析
    plt.figure(figsize=(10, 6))
    
    # 定义基尼系数分类
    def classify_gini(gini):
        if gini < 0.2:
            return '均匀扩张 (0-0.2)'
        elif gini < 0.4:
            return '相对均匀 (0.2-0.4)'
        elif gini < 0.6:
            return '中等集中 (0.4-0.6)'
        elif gini < 0.8:
            return '高度集中 (0.6-0.8)'
        else:
            return '极度集中 (0.8-1.0)'
    
    df['Gini_Category'] = df['Gini_Coefficient'].apply(classify_gini)
    
    # 绘制分类统计
    category_counts = df['Gini_Category'].value_counts()
    plt.pie(category_counts.values, labels=category_counts.index, autopct='%1.1f%%')
    plt.title('城市扩张模式分布', fontproperties=font, fontsize=14)
    
    # 保存饼图
    pie_chart_path = os.path.join(chart_dir, "gini_category_distribution.png")
    plt.savefig(pie_chart_path, dpi=300, bbox_inches='tight')
    logging.info(f"扩张模式分布图已保存到: {pie_chart_path}")
    plt.close()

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
    logging.info("基尼系数计算汇总报告")
    logging.info("="*60)
    
    # 基本统计
    logging.info(f"处理城市数量: {len(df)}")
    
    # 基尼系数统计
    gini_stats = df['Gini_Coefficient'].describe()
    logging.info(f"\n基尼系数统计:")
    logging.info(f"  平均值: {gini_stats['mean']:.4f}")
    logging.info(f"  标准差: {gini_stats['std']:.4f}")
    logging.info(f"  最小值: {gini_stats['min']:.4f}")
    logging.info(f"  最大值: {gini_stats['max']:.4f}")
    logging.info(f"  中位数: {gini_stats['50%']:.4f}")
    
    # 扩张模式分类统计
    def classify_gini(gini):
        if gini < 0.2:
            return '均匀扩张'
        elif gini < 0.4:
            return '相对均匀'
        elif gini < 0.6:
            return '中等集中'
        elif gini < 0.8:
            return '高度集中'
        else:
            return '极度集中'
    
    df['Gini_Category'] = df['Gini_Coefficient'].apply(classify_gini)
    category_counts = df['Gini_Category'].value_counts()
    
    logging.info(f"\n扩张模式分布:")
    for category, count in category_counts.items():
        percentage = count / len(df) * 100
        logging.info(f"  {category}: {count} 个城市 ({percentage:.1f}%)")
    
    # 扩张统计
    logging.info(f"\n扩张统计:")
    logging.info(f"  平均总扩张量: {df['Total_Expansion'].mean():.0f} 像素")
    logging.info(f"  平均扩张年数: {df['Expansion_Years'].mean():.1f} 年")
    logging.info(f"  平均年度扩张量: {df['Avg_Annual_Expansion'].mean():.0f} 像素/年")
    
    logging.info("="*60)

# ==================== 主程序 ====================

def main():
    """
    主函数：执行基尼系数计算
    """
    # 设置日志
    log_file = setup_logging()
    logging.info("="*80)
    logging.info("计算城市不透水面扩张的基尼系数")
    logging.info("="*80)
    logging.info(f"日志文件: {log_file}")
    
    # 创建输出目录
    os.makedirs(OUTPUT_DIR, exist_ok=True)
    
    try:
        # 1. 加载和验证数据
        logging.info("步骤1: 加载和验证输入数据...")
        df = load_and_validate_data(INPUT_CSV_PATH)
        
        # 2. 计算基尼系数
        logging.info("步骤2: 计算基尼系数...")
        start_time = time.time()
        result_df = calculate_all_gini_coefficients(df)
        
        # 3. 生成可视化
        logging.info("步骤3: 生成可视化图表...")
        generate_visualizations(result_df, OUTPUT_DIR)
        
        # 4. 保存结果
        logging.info("步骤4: 保存计算结果...")
        save_results(result_df, OUTPUT_CSV_PATH)
        
        # 5. 生成汇总报告
        generate_summary_report(result_df)
        
        # 6. 输出总结
        elapsed_time = time.time() - start_time
        logging.info(f"\n=== 处理完成 ===")
        logging.info(f"总耗时: {elapsed_time:.2f}秒 ({elapsed_time/60:.2f}分钟)")
        logging.info(f"输出文件: {OUTPUT_CSV_PATH}")
        logging.info(f"日志文件: {log_file}")
        
    except Exception as e:
        logging.error(f"处理过程中发生错误: {e}")
        import traceback
        logging.error(traceback.format_exc())
        sys.exit(1)

if __name__ == "__main__":
    main()

