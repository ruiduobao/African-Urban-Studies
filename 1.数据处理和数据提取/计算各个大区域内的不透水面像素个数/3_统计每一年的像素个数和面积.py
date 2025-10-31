#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
脚本名称: 3_统计每一年的像素个数和面积.py
脚本目的: 根据已统计的像素个数CSV文件，计算每年各个区域的累积不透水面面积
作者: 锐多宝 (ruiduobao)
创建时间: 2025年

功能说明:
1. 读取像素统计CSV文件
2. 根据像素值映射年份（1=1972年，2=1978年，3=1985年，4=1986年，之后每年递增到39=2021年）
3. 计算每个区域每年的累积不透水面面积（像素个数×0.000883907平方公里）
4. 不透水面像素一旦出现就不会消失，需要累积计算
5. 输出结果到指定目录
"""

import pandas as pd
import numpy as np
import os
from datetime import datetime
import logging

# 配置日志
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s - %(message)s',
    handlers=[
        logging.FileHandler('area_calculation.log', encoding='utf-8'),
        logging.StreamHandler()
    ]
)
logger = logging.getLogger(__name__)

def create_year_mapping():
    """
    创建像素值到年份的映射关系
    1=1972年，2=1978年，3=1985年，4=1986年，之后每年递增到39=2021年
    """
    year_mapping = {}
    year_mapping[1] = 1972  # 像素值1对应1972年
    year_mapping[2] = 1978  # 像素值2对应1978年
    year_mapping[3] = 1985  # 像素值3对应1985年
    year_mapping[4] = 1986  # 像素值4对应1986年
    
    # 从1987年开始，每年递增
    current_year = 1987
    for pixel_value in range(5, 40):  # 像素值5-39
        year_mapping[pixel_value] = current_year
        current_year += 1
    
    logger.info(f"创建年份映射完成，共{len(year_mapping)}个年份")
    logger.info(f"年份范围：{min(year_mapping.values())} - {max(year_mapping.values())}")
    
    return year_mapping

def load_pixel_data(csv_path):
    """
    加载像素统计CSV文件
    """
    try:
        logger.info(f"正在读取CSV文件: {csv_path}")
        df = pd.read_csv(csv_path, encoding='utf-8')
        logger.info(f"成功读取CSV文件，数据形状: {df.shape}")
        logger.info(f"列名: {list(df.columns)}")
        
        # 显示前几行数据
        logger.info("数据预览:")
        logger.info(df.head().to_string())
        
        return df
    except Exception as e:
        logger.error(f"读取CSV文件失败: {e}")
        raise

def calculate_cumulative_areas(df, year_mapping, pixel_area=0.000883907):
    """
    计算每个区域每年的累积不透水面面积
    
    参数:
    - df: 像素统计数据框
    - year_mapping: 像素值到年份的映射
    - pixel_area: 每个像素的面积（平方公里）
    """
    logger.info("开始计算累积面积...")
    
    # 获取所有区域名称（假设第一列是区域名称）
    region_col = df.columns[0]
    regions = df[region_col].unique()
    logger.info(f"发现{len(regions)}个区域")
    
    # 获取像素值列（排除区域名称列）
    pixel_columns = [col for col in df.columns if col.startswith('pixel_value_')]
    logger.info(f"发现{len(pixel_columns)}个像素值列: {pixel_columns[:5]}...")  # 显示前5个列名
    
    # 创建结果列表
    results = []
    
    # 获取所有年份并排序
    all_years = sorted(year_mapping.values())
    logger.info(f"计算年份范围: {min(all_years)} - {max(all_years)}")
    
    # 为每个区域计算累积面积
    for region in regions:
        logger.info(f"正在处理区域: {region}")
        
        # 获取该区域的数据
        region_data = df[df[region_col] == region].iloc[0]
        
        # 为每个年份计算累积面积
        for year in all_years:
            cumulative_pixels = 0
            
            # 累积该年份及之前所有年份的像素数
            for pixel_value, mapped_year in year_mapping.items():
                if mapped_year <= year:
                    pixel_col = f'pixel_value_{pixel_value}'
                    if pixel_col in pixel_columns:
                        pixel_count = region_data.get(pixel_col, 0)
                        if pd.notna(pixel_count) and pixel_count > 0:
                            cumulative_pixels += pixel_count
                            # 添加调试信息
                            if year == 2021 and region == regions[0]:  # 只为第一个区域的最后一年打印调试信息
                                logger.info(f"  年份{mapped_year}(像素值{pixel_value}): {pixel_count}个像素")
            
            # 计算累积面积（平方公里）
            cumulative_area = cumulative_pixels * pixel_area
            
            # 添加到结果
            results.append({
                '区域': region,
                '年份': year,
                '累积像素数': cumulative_pixels,
                '累积面积_平方公里': cumulative_area
            })
    
    # 转换为DataFrame
    result_df = pd.DataFrame(results)
    logger.info(f"累积面积计算完成，结果数据形状: {result_df.shape}")
    
    return result_df

def save_results(result_df, output_dir):
    """
    保存计算结果到指定目录
    """
    # 确保输出目录存在
    os.makedirs(output_dir, exist_ok=True)
    
    # 生成时间戳
    timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')
    
    # 保存总体结果
    output_file = os.path.join(output_dir, f'累积面积统计_{timestamp}.csv')
    result_df.to_csv(output_file, index=False, encoding='utf-8-sig')
    logger.info(f"总体结果已保存到: {output_file}")
    
    # 为每个区域单独保存文件
    regions = result_df['区域'].unique()
    for region in regions:
        region_data = result_df[result_df['区域'] == region]
        region_file = os.path.join(output_dir, f'{region}_累积面积_{timestamp}.csv')
        region_data.to_csv(region_file, index=False, encoding='utf-8-sig')
        logger.info(f"区域 {region} 的结果已保存到: {region_file}")
    
    # 生成汇总统计
    summary_stats = result_df.groupby('年份').agg({
        '累积像素数': 'sum',
        '累积面积_平方公里': 'sum'
    }).reset_index()
    
    summary_file = os.path.join(output_dir, f'年度汇总统计_{timestamp}.csv')
    summary_stats.to_csv(summary_file, index=False, encoding='utf-8-sig')
    logger.info(f"年度汇总统计已保存到: {summary_file}")
    
    # 新增功能：生成透视表格式的输出（年份为行，区域为列）
    logger.info("正在生成透视表格式的输出...")
    
    # 创建透视表：年份为行，区域为列，值为累积面积
    pivot_table = result_df.pivot(index='年份', columns='区域', values='累积面积_平方公里')
    
    # 重置索引，使年份成为普通列
    pivot_table = pivot_table.reset_index()
    
    # 重命名列名，确保格式清晰
    pivot_table.columns.name = None  # 移除列名的名称
    
    # 获取区域列并重命名为更具描述性的名称
    region_columns = [col for col in pivot_table.columns if col != '年份']
    region_columns.sort()  # 按字母顺序排序区域名称
    
    # 创建区域列名映射，使其更具描述性
    region_mapping = {}
    for i, region in enumerate(region_columns):
        region_mapping[region] = f'区域{region}'
    
    # 重命名列
    pivot_table = pivot_table.rename(columns=region_mapping)
    
    # 重新排序列（年份列保持第一位，其他区域列按原顺序排序）
    new_region_columns = [f'区域{region}' for region in region_columns]
    pivot_table = pivot_table[['年份'] + new_region_columns]
    
    # 填充缺失值为0（如果某些年份某些区域没有数据）
    pivot_table = pivot_table.fillna(0)
    
    # 保存透视表
    pivot_file = os.path.join(output_dir, f'透视表_年份区域面积_{timestamp}.csv')
    pivot_table.to_csv(pivot_file, index=False, encoding='utf-8-sig')
    logger.info(f"透视表格式结果已保存到: {pivot_file}")
    
    # 显示透视表的基本信息
    logger.info(f"透视表维度: {pivot_table.shape[0]}年份 × {pivot_table.shape[1]-1}区域")
    logger.info(f"透视表列名: {list(pivot_table.columns)}")
    
    # 显示透视表的前几行作为预览
    logger.info("透视表预览（前5行）:")
    logger.info(pivot_table.head().to_string(index=False))
    
    return output_file

def main():
    """
    主函数
    """
    logger.info("=" * 60)
    logger.info("开始执行不透水面面积统计脚本")
    logger.info("=" * 60)
    
    # 输入文件路径
    csv_path = r"F:\BaiduSyncdisk\论文\非洲城市发展和驱动力分析\制图\非洲各个分区面积增长\面积增长统计\pixel_count_results_20250814_195146.csv"
    
    # 输出目录
    output_dir = r"F:\BaiduSyncdisk\论文\非洲城市发展和驱动力分析\制图\非洲各个分区面积增长\面积增长统计"
    
    # 每个像素的面积（平方公里）
    pixel_area = 0.000883907
    
    try:
        # 1. 创建年份映射
        year_mapping = create_year_mapping()
        
        # 2. 加载像素数据
        df = load_pixel_data(csv_path)
        
        # 3. 计算累积面积
        result_df = calculate_cumulative_areas(df, year_mapping, pixel_area)
        
        # 4. 保存结果
        output_file = save_results(result_df, output_dir)
        
        # 5. 显示统计信息
        logger.info("\n" + "="*50)
        logger.info("计算完成！统计信息:")
        logger.info(f"处理区域数: {result_df['区域'].nunique()}")
        logger.info(f"计算年份数: {result_df['年份'].nunique()}")
        logger.info(f"总记录数: {len(result_df)}")
        logger.info(f"最大累积面积: {result_df['累积面积_平方公里'].max():.2f} 平方公里")
        logger.info(f"最终年份总面积: {result_df[result_df['年份'] == result_df['年份'].max()]['累积面积_平方公里'].sum():.2f} 平方公里")
        logger.info("="*50)
        
    except Exception as e:
        logger.error(f"脚本执行失败: {e}")
        raise

if __name__ == "__main__":
    main()