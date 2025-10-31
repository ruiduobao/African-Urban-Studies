# -*- coding: utf-8 -*-
"""
目的：计算多个城市在不同时间段内的景观扩张指数（Landscape Expansion Index, LEI）
功能：
1. 理解LEI概念：分析新增城市斑块相对于已有建成区的空间关系
2. 使用分块处理策略，避免内存溢出问题
3. 通过缓冲区分析计算Ao（旧区相交面积）和Av（空区相交面积）
4. 根据LEI值分类增长模式：填充式(>50)、边缘扩张式(0-50)、飞地式(=0)
5. 输出详细的CSV统计结果

💡 内存优化：采用分块处理策略，适用于大型栅格数据集

LEI计算原理：
- LEI = 100 × Ao / (Ao + Av)
- Ao：缓冲区与旧有建成区相交的面积（像素数）
- Av：缓冲区与空置区域相交的面积（像素数）
- 缓冲区：新增斑块外围的一圈区域

增长模式分类：
- 填充式 (Infilling): LEI > 50
- 边缘扩张式 (Edge-expansion): 0 < LEI ≤ 50
- 飞地式 (Outlying): LEI = 0

输入数据：
- 城市ID栅格：city_id_raster.tif
- 原始建成区栅格：GISA_Africa_YYYY_binary.tif
- 城市增长栅格：Growth_YYYY_end-YYYY_start.tif

输出数据：
- CSV文件：lei_analysis_results_vectorized.csv
- 列名：city_id, period, patch_id, patch_area_sqm, Ao_pixels, Av_pixels, lei_value, growth_type

作者：锐多宝 (ruiduobao)
日期：2025-07-16
"""

import os
import sys
import time
import logging
from pathlib import Path
from datetime import datetime
import numpy as np
import pandas as pd
import rasterio
from scipy import ndimage as ndi
from tqdm import tqdm
import warnings
warnings.filterwarnings('ignore')

# ==================== 配置参数 ====================

# 输入文件路径配置
CITY_ID_RASTER = Path(r"F:\BaiduSyncdisk\论文\非洲城市发展和驱动力分析\数据\处理结果\GASA_新的统计_2025.07.16\城市矢量数据\city_id_raster.tif")
URBAN_DATA_DIR = Path(r"F:\BaiduSyncdisk\论文\非洲城市发展和驱动力分析\数据\GISA_不透水面\逐年GISA")
GROWTH_DATA_DIR = Path(r"F:\BaiduSyncdisk\论文\非洲城市发展和驱动力分析\数据\GISA_不透水面\GISA栅格差值数据")

# 输出文件路径配置
OUTPUT_DIR = Path(r"F:\BaiduSyncdisk\论文\非洲城市发展和驱动力分析\数据\处理结果\GASA_新的统计_2025.07.16\LEI分析结果")
OUTPUT_FILE = OUTPUT_DIR / "lei_analysis_results_vectorized.csv"
LOG_DIR = OUTPUT_DIR / "logs"

# 时间间隔配置（与差值处理脚本保持一致）
TIME_PERIODS = [
    (1978, 1972),  # 1978-1972
    (1985, 1978),  # 1985-1978
    (1990, 1985),  # 1990-1985
    # 之后每隔5年
    (1995, 1990), (2000, 1995), (2005, 2000), (2010, 2005), (2015, 2010), (2020, 2015)
]

# 处理参数配置
NODATA_VALUE = -99  # 城市ID栅格的NoData值
PIXEL_SIZE = 30  # 像素大小（米）
PIXEL_AREA_SQM =30.087 * 29.37837  # 每个像素的面积（平方米）

# ==================== 日志配置 ====================

def setup_logging():
    """
    设置日志记录系统
    
    返回:
        str: 日志文件路径
    """
    # 创建日志目录
    LOG_DIR.mkdir(parents=True, exist_ok=True)
    
    # 设置日志文件名（包含时间戳）
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    log_file = LOG_DIR / f"lei_analysis_vectorized_{timestamp}.log"
    
    # 配置日志格式
    logging.basicConfig(
        level=logging.INFO,
        format='%(asctime)s - %(levelname)s - %(message)s',
        handlers=[
            logging.FileHandler(log_file, encoding='utf-8'),
            logging.StreamHandler(sys.stdout)
        ]
    )
    
    return str(log_file)

# ==================== 核心处理函数 ====================

def get_raster_info():
    """
    获取栅格基本信息（不加载数据到内存）
    
    返回:
        dict: 栅格信息字典
    """
    logging.info("获取城市ID栅格信息...")
    
    if not CITY_ID_RASTER.exists():
        raise FileNotFoundError(f"城市ID栅格文件不存在: {CITY_ID_RASTER}")
    
    with rasterio.open(CITY_ID_RASTER) as src:
        raster_info = {
            'profile': src.profile.copy(),
            'width': src.width,
            'height': src.height,
            'crs': src.crs,
            'transform': src.transform,
            'nodata': src.nodata
        }
        
        logging.info(f"城市ID栅格信息:")
        logging.info(f"  尺寸: {src.width} x {src.height}")
        logging.info(f"  数据类型: {src.dtypes[0]}")
        logging.info(f"  NoData值: {src.nodata}")
        
        # 计算内存需求
        memory_gb = (src.width * src.height * 2) / (1024**3)  # int16 = 2 bytes
        logging.info(f"  完整加载需要内存: {memory_gb:.1f} GB")
    
    return raster_info

def load_raster_chunk(file_path, window, description="栅格"):
    """
    加载栅格数据块
    
    参数:
        file_path (Path): 文件路径
        window: rasterio窗口对象
        description (str): 数据描述
    
    返回:
        np.ndarray: 栅格数组块
    """
    if not file_path.exists():
        raise FileNotFoundError(f"{description}文件不存在: {file_path}")
    
    with rasterio.open(file_path) as src:
        array_chunk = src.read(1, window=window)
        
    return array_chunk

def create_buffer_zone(growth_array):
    """
    创建新增斑块的缓冲区
    
    参数:
        growth_array (np.ndarray): 城市增长数组（二值）
    
    返回:
        np.ndarray: 缓冲区数组（二值）
    """
    logging.info("创建缓冲区...")
    
    # 对增长区域进行膨胀操作（3x3结构元素）
    structure = ndi.generate_binary_structure(2, 1)  # 4连通
    dilated_patches = ndi.binary_dilation(growth_array, structure=structure)
    
    # 缓冲区 = 膨胀区域 - 原始增长区域
    buffer_zone = dilated_patches & ~growth_array
    
    buffer_pixels = np.sum(buffer_zone)
    logging.info(f"  缓冲区像素数: {buffer_pixels:,}")
    
    return buffer_zone

def identify_growth_patches(growth_array):
    """
    识别城市增长斑块
    
    参数:
        growth_array (np.ndarray): 城市增长数组（二值）
    
    返回:
        tuple: (labeled_patches, num_patches)
    """
    logging.info("识别增长斑块...")
    
    # 使用8连通进行斑块标记
    structure = ndi.generate_binary_structure(2, 2)  # 8连通
    labeled_patches, num_patches = ndi.label(growth_array, structure=structure)
    
    logging.info(f"  检测到 {num_patches} 个增长斑块")
    
    return labeled_patches, num_patches

def calculate_zonal_statistics(labeled_patches, num_patches, city_id_array, 
                             growth_array, buffer_zone, start_year_urban_array):
    """
    计算分区统计（向量化）
    
    参数:
        labeled_patches (np.ndarray): 标记的斑块数组
        num_patches (int): 斑块数量
        city_id_array (np.ndarray): 城市ID数组
        growth_array (np.ndarray): 增长数组
        buffer_zone (np.ndarray): 缓冲区数组
        start_year_urban_array (np.ndarray): 起始年份建成区数组
    
    返回:
        dict: 统计结果字典
    """
    logging.info("计算分区统计...")
    
    if num_patches == 0:
        logging.warning("没有检测到增长斑块")
        return {
            'patch_ids': np.array([]),
            'patch_city_ids': np.array([]),
            'patch_area_pixels': np.array([]),
            'Ao_pixels': np.array([]),
            'Av_pixels': np.array([])
        }
    
    # 创建斑块索引
    patch_ids = np.arange(1, num_patches + 1)
    
    # 创建Ao和Av计算掩码
    old_urban_mask = (start_year_urban_array == 1)
    vacant_land_mask = (start_year_urban_array == 0)
    
    # Ao：缓冲区与旧有建成区相交的区域
    Ao_mask = buffer_zone & old_urban_mask
    # Av：缓冲区与空置区域相交的区域
    Av_mask = buffer_zone & vacant_land_mask
    
    logging.info("  计算各斑块统计指标...")
    
    # 计算每个斑块的统计指标
    patch_area_pixels = ndi.sum(growth_array, labels=labeled_patches, index=patch_ids)
    Ao_pixels = ndi.sum(Ao_mask, labels=labeled_patches, index=patch_ids)
    Av_pixels = ndi.sum(Av_mask, labels=labeled_patches, index=patch_ids)
    
    # 关联斑块与城市ID（使用最小值，因为一个斑块应该只属于一个城市）
    # 对于跨城市的斑块，取最小的有效城市ID
    patch_city_ids = ndi.minimum(city_id_array, labels=labeled_patches, index=patch_ids)
    
    # 处理可能的无效城市ID
    valid_mask = (patch_city_ids != NODATA_VALUE) & (patch_city_ids > 0)
    
    logging.info(f"  有效斑块数: {np.sum(valid_mask)} / {num_patches}")
    
    return {
        'patch_ids': patch_ids[valid_mask],
        'patch_city_ids': patch_city_ids[valid_mask],
        'patch_area_pixels': patch_area_pixels[valid_mask],
        'Ao_pixels': Ao_pixels[valid_mask],
        'Av_pixels': Av_pixels[valid_mask]
    }

def calculate_lei_values(stats_dict, period):
    """
    计算LEI值和增长类型
    
    参数:
        stats_dict (dict): 统计结果字典
        period (tuple): 时间段 (end_year, start_year)
    
    返回:
        pd.DataFrame: LEI分析结果
    """
    if len(stats_dict['patch_ids']) == 0:
        logging.warning(f"时间段 {period[0]}-{period[1]} 没有有效的斑块数据")
        return pd.DataFrame()
    
    logging.info("计算LEI值和增长类型...")
    
    # 创建DataFrame
    df = pd.DataFrame({
        'city_id': stats_dict['patch_city_ids'],
        'period': f"{period[0]}-{period[1]}",
        'patch_id': stats_dict['patch_ids'],
        'patch_area_pixels': stats_dict['patch_area_pixels'],
        'patch_area_sqm': stats_dict['patch_area_pixels'] * PIXEL_AREA_SQM,
        'Ao_pixels': stats_dict['Ao_pixels'],
        'Av_pixels': stats_dict['Av_pixels']
    })
    
    # 计算LEI值（向量化）
    total_buffer_pixels = df['Ao_pixels'] + df['Av_pixels']
    
    # 处理分母为0的情况（LEI = 0）
    df['lei_value'] = np.where(
        total_buffer_pixels > 0,
        100.0 * df['Ao_pixels'] / total_buffer_pixels,
        0.0
    )
    
    # 分类增长类型（向量化）
    conditions = [
        df['lei_value'] > 50,
        (df['lei_value'] > 0) & (df['lei_value'] <= 50),
        df['lei_value'] == 0
    ]
    choices = ['Infilling', 'Edge-expansion', 'Outlying']
    df['growth_type'] = np.select(conditions, choices, default='Unknown')
    
    # 统计结果
    total_patches = len(df)
    infilling_count = np.sum(df['growth_type'] == 'Infilling')
    edge_expansion_count = np.sum(df['growth_type'] == 'Edge-expansion')
    outlying_count = np.sum(df['growth_type'] == 'Outlying')
    
    logging.info(f"  LEI计算完成:")
    logging.info(f"    总斑块数: {total_patches}")
    logging.info(f"    填充式: {infilling_count} ({infilling_count/total_patches*100:.1f}%)")
    logging.info(f"    边缘扩张式: {edge_expansion_count} ({edge_expansion_count/total_patches*100:.1f}%)")
    logging.info(f"    飞地式: {outlying_count} ({outlying_count/total_patches*100:.1f}%)")
    
    return df

def process_single_period_chunked(period, raster_info):
    """
    使用分块策略处理单个时间段的LEI计算
    
    参数:
        period (tuple): 时间段 (end_year, start_year)
        raster_info (dict): 栅格信息字典
    
    返回:
        pd.DataFrame: 该时间段的LEI分析结果
    """
    end_year, start_year = period
    logging.info(f"\n处理时间段: {end_year}-{start_year}")
    
    try:
        # 构建文件路径
        growth_file = GROWTH_DATA_DIR / f"Growth_{end_year}-{start_year}.tif"
        start_urban_file = URBAN_DATA_DIR / f"GISA_Africa_{start_year}_binary.tif"
        
        # 检查文件存在性
        if not growth_file.exists():
            logging.error(f"增长文件不存在: {growth_file}")
            return pd.DataFrame()
        
        if not start_urban_file.exists():
            logging.error(f"起始年份文件不存在: {start_urban_file}")
            return pd.DataFrame()
        
        # 计算分块参数
        chunk_size = 2048  # 每块2048x2048像素
        height = raster_info['height']
        width = raster_info['width']
        
        num_chunks_y = (height + chunk_size - 1) // chunk_size
        num_chunks_x = (width + chunk_size - 1) // chunk_size
        total_chunks = num_chunks_y * num_chunks_x
        
        logging.info(f"  将分为 {total_chunks} 个块处理 ({num_chunks_y}x{num_chunks_x})")
        
        # 存储所有块的结果
        all_chunk_results = []
        global_patch_id = 1  # 全局斑块ID计数器
        
        # 分块处理
        for y_idx in tqdm(range(num_chunks_y), desc=f"处理 {end_year}-{start_year}"):
            for x_idx in range(num_chunks_x):
                # 计算当前块的范围
                y_start = y_idx * chunk_size
                x_start = x_idx * chunk_size
                y_end = min(y_start + chunk_size, height)
                x_end = min(x_start + chunk_size, width)
                
                # 创建窗口
                from rasterio.windows import Window
                window = Window(x_start, y_start, x_end - x_start, y_end - y_start)
                
                # 加载当前块的数据
                try:
                    growth_chunk = load_raster_chunk(growth_file, window, "增长")
                    start_urban_chunk = load_raster_chunk(start_urban_file, window, "起始建成区")
                    city_id_chunk = load_raster_chunk(CITY_ID_RASTER, window, "城市ID")
                    
                    # 处理当前块
                    chunk_results = process_chunk_lei(
                        growth_chunk, start_urban_chunk, city_id_chunk,
                        period, global_patch_id, x_start, y_start
                    )
                    
                    if not chunk_results.empty:
                        all_chunk_results.append(chunk_results)
                        global_patch_id += len(chunk_results)
                    
                except Exception as e:
                    logging.warning(f"处理块 ({y_idx}, {x_idx}) 时发生错误: {e}")
                    continue
        
        # 合并所有块的结果
        if all_chunk_results:
            period_results = pd.concat(all_chunk_results, ignore_index=True)
            logging.info(f"  时间段 {end_year}-{start_year} 处理完成，获得 {len(period_results)} 个斑块")
            return period_results
        else:
            logging.warning(f"  时间段 {end_year}-{start_year} 没有有效结果")
            return pd.DataFrame()
        
    except Exception as e:
        logging.error(f"处理时间段 {end_year}-{start_year} 时发生错误: {e}")
        return pd.DataFrame()

def process_chunk_lei(growth_chunk, start_urban_chunk, city_id_chunk, 
                     period, start_patch_id, x_offset, y_offset):
    """
    处理单个数据块的LEI计算
    
    参数:
        growth_chunk (np.ndarray): 增长数据块
        start_urban_chunk (np.ndarray): 起始建成区数据块
        city_id_chunk (np.ndarray): 城市ID数据块
        period (tuple): 时间段
        start_patch_id (int): 起始斑块ID
        x_offset (int): X偏移量
        y_offset (int): Y偏移量
    
    返回:
        pd.DataFrame: 块的LEI分析结果
    """
    # 检查是否有增长像素
    if np.sum(growth_chunk) == 0:
        return pd.DataFrame()
    
    # 识别增长斑块
    labeled_patches, num_patches = identify_growth_patches(growth_chunk)
    
    if num_patches == 0:
        return pd.DataFrame()
    
    # 创建缓冲区
    buffer_zone = create_buffer_zone(growth_chunk)
    
    # 计算分区统计
    stats_dict = calculate_zonal_statistics(
        labeled_patches, num_patches, city_id_chunk,
        growth_chunk, buffer_zone, start_urban_chunk
    )
    
    if len(stats_dict['patch_ids']) == 0:
        return pd.DataFrame()
    
    # 调整斑块ID（加上全局偏移）
    stats_dict['patch_ids'] = stats_dict['patch_ids'] + start_patch_id - 1
    
    # 计算LEI值
    chunk_results = calculate_lei_values(stats_dict, period)
    
    return chunk_results

# ==================== 主函数 ====================

def main():
    """
    主函数：执行多年LEI统计分析
    """
    # 设置日志
    log_file = setup_logging()
    logging.info("开始多年LEI统计分析（向量化版本）")
    logging.info(f"日志文件: {log_file}")
    
    # 内存优化说明
    logging.info("💡 使用分块处理策略，适用于大型栅格数据集")
    logging.info("💡 内存使用已优化，无需大量内存")
    
    # 检查输入文件和目录
    if not CITY_ID_RASTER.exists():
        logging.error(f"城市ID栅格文件不存在: {CITY_ID_RASTER}")
        return
    
    if not URBAN_DATA_DIR.exists():
        logging.error(f"建成区数据目录不存在: {URBAN_DATA_DIR}")
        return
    
    if not GROWTH_DATA_DIR.exists():
        logging.error(f"增长数据目录不存在: {GROWTH_DATA_DIR}")
        return
    
    # 创建输出目录
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    logging.info(f"输出目录: {OUTPUT_DIR}")
    
    # 显示处理配置
    logging.info(f"将处理 {len(TIME_PERIODS)} 个时间段")
    logging.info("时间段列表:")
    for i, (end_year, start_year) in enumerate(TIME_PERIODS, 1):
        logging.info(f"  {i:2d}. {end_year}-{start_year}")
    
    # 开始处理
    start_time = time.time()
    
    try:
        # 获取栅格信息（不加载数据到内存）
        raster_info = get_raster_info()
        
        # 存储所有时间段的结果
        all_results = []
        successful_periods = 0
        failed_periods = 0
        
        # 处理每个时间段
        for period in TIME_PERIODS:
            period_results = process_single_period_chunked(period, raster_info)
            
            if not period_results.empty:
                all_results.append(period_results)
                successful_periods += 1
                logging.info(f"  时间段 {period[0]}-{period[1]} 处理成功，获得 {len(period_results)} 个斑块")
            else:
                failed_periods += 1
                logging.warning(f"  时间段 {period[0]}-{period[1]} 处理失败或无数据")
        
        # 合并所有结果
        if all_results:
            logging.info("\n合并所有时间段的结果...")
            final_results = pd.concat(all_results, ignore_index=True)
            
            # 保存结果
            final_results.to_csv(OUTPUT_FILE, index=False, encoding='utf-8')
            
            # 统计最终结果
            total_patches = len(final_results)
            total_cities = final_results['city_id'].nunique()
            total_periods = final_results['period'].nunique()
            
            logging.info(f"\n=== 最终统计结果 ===")
            logging.info(f"总斑块数: {total_patches:,}")
            logging.info(f"涉及城市数: {total_cities}")
            logging.info(f"处理时间段数: {total_periods}")
            
            # 按增长类型统计
            growth_type_stats = final_results['growth_type'].value_counts()
            logging.info("\n增长类型统计:")
            for growth_type, count in growth_type_stats.items():
                percentage = (count / total_patches) * 100
                logging.info(f"  {growth_type}: {count:,} ({percentage:.1f}%)")
            
            # 按时间段统计
            period_stats = final_results['period'].value_counts().sort_index()
            logging.info("\n各时间段斑块数:")
            for period, count in period_stats.items():
                logging.info(f"  {period}: {count:,}")
            
            logging.info(f"\n结果已保存到: {OUTPUT_FILE}")
            
        else:
            logging.error("没有任何时间段产生有效结果")
            return
        
    except Exception as e:
        logging.error(f"主处理过程中发生错误: {e}")
        import traceback
        logging.error(traceback.format_exc())
        return
    
    # 处理完成统计
    end_time = time.time()
    total_time = end_time - start_time
    
    logging.info(f"\n=== 处理总结 ===")
    logging.info(f"总处理时间: {total_time:.2f} 秒")
    logging.info(f"成功处理: {successful_periods} 个时间段")
    logging.info(f"处理失败: {failed_periods} 个时间段")
    logging.info(f"平均每个时间段处理时间: {total_time/len(TIME_PERIODS):.2f} 秒")
    
    if failed_periods == 0:
        logging.info("所有时间段处理完成！")
    else:
        logging.warning(f"有 {failed_periods} 个时间段处理失败，请检查错误信息")
    
    logging.info("多年LEI统计分析完成")

if __name__ == "__main__":
    main()