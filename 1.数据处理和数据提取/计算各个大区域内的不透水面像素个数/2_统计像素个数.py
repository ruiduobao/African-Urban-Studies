# -*- coding: utf-8 -*-
"""
统计像素个数脚本
目的：统计裁剪后TIF文件中1-39像素值的个数并输出到CSV文件
作者：锐多宝 (ruiduobao)
日期：2025年

功能说明：
1. 读取clipped_rasters目录中的所有TIF文件
2. 统计每个TIF文件中像素值1-39的个数（0为空值）
3. 使用多进程提高计算效率
4. 输出结果到CSV文件

性能优化：
- 使用多进程并行处理多个TIF文件
- 高效的numpy数组操作进行像素值统计
- 批量处理减少I/O开销
"""

import os
import sys
import time
import logging
import glob
from datetime import datetime
import numpy as np
import pandas as pd
from osgeo import gdal
from multiprocessing import Pool, cpu_count
from functools import partial
import warnings
warnings.filterwarnings('ignore')

# 配置GDAL
gdal.UseExceptions()

# 输入输出路径
INPUT_DIR = r"F:\BaiduSyncdisk\论文\非洲城市发展和驱动力分析\制图\非洲各个分区面积增长\面积增长统计\clipped_rasters"
OUTPUT_DIR = r"F:\BaiduSyncdisk\论文\非洲城市发展和驱动力分析\制图\非洲各个分区面积增长\面积增长统计"

# 全局进度跟踪变量
GLOBAL_PROGRESS = {
    'total_files': 0,
    'completed_files': 0,
    'start_time': None,
    'current_file': None
}

# 创建输出目录
os.makedirs(OUTPUT_DIR, exist_ok=True)

# 设置日志
log_file = os.path.join(OUTPUT_DIR, f"pixel_count_log_{datetime.now().strftime('%Y%m%d_%H%M%S')}.txt")
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s - %(message)s',
    handlers=[
        logging.FileHandler(log_file, encoding='utf-8'),
        logging.StreamHandler(sys.stdout)
    ]
)
logger = logging.getLogger(__name__)

def update_progress(file_name=None, completed=False):
    """
    更新全局进度信息并显示详细进度
    
    Args:
        file_name (str): 当前处理的文件名
        completed (bool): 是否完成当前文件处理
    """
    if file_name is not None:
        GLOBAL_PROGRESS['current_file'] = file_name
    
    if completed:
        GLOBAL_PROGRESS['completed_files'] += 1
    
    # 计算进度百分比
    if GLOBAL_PROGRESS['total_files'] > 0:
        progress_percent = (GLOBAL_PROGRESS['completed_files'] / GLOBAL_PROGRESS['total_files']) * 100
        
        # 计算剩余时间估算
        if GLOBAL_PROGRESS['start_time'] and GLOBAL_PROGRESS['completed_files'] > 0:
            elapsed_time = time.time() - GLOBAL_PROGRESS['start_time']
            avg_time_per_file = elapsed_time / GLOBAL_PROGRESS['completed_files']
            remaining_files = GLOBAL_PROGRESS['total_files'] - GLOBAL_PROGRESS['completed_files']
            estimated_remaining_time = avg_time_per_file * remaining_files
            
            # 格式化时间显示
            def format_time(seconds):
                hours = int(seconds // 3600)
                minutes = int((seconds % 3600) // 60)
                secs = int(seconds % 60)
                if hours > 0:
                    return f"{hours}小时{minutes}分{secs}秒"
                elif minutes > 0:
                    return f"{minutes}分{secs}秒"
                else:
                    return f"{secs}秒"
            
            logger.info(f"进度: {GLOBAL_PROGRESS['completed_files']}/{GLOBAL_PROGRESS['total_files']} "
                       f"({progress_percent:.1f}%) - 已用时: {format_time(elapsed_time)} - "
                       f"预计剩余: {format_time(estimated_remaining_time)}")
        else:
            logger.info(f"进度: {GLOBAL_PROGRESS['completed_files']}/{GLOBAL_PROGRESS['total_files']} "
                       f"({progress_percent:.1f}%)")

def count_pixels_in_tif(tif_path, chunk_size=2048):
    """
    统计单个TIF文件中各像素值的个数（使用分块读取避免内存溢出）
    
    Args:
        tif_path (str): TIF文件路径
        chunk_size (int): 分块大小，默认2048x2048
    
    Returns:
        dict: 包含文件信息和像素统计结果的字典
    """
    try:
        # 从文件名中提取要素FID
        filename = os.path.basename(tif_path)
        if filename.startswith('feature_') and filename.endswith('_clipped.tif'):
            fid_str = filename.replace('feature_', '').replace('_clipped.tif', '')
            try:
                feature_fid = int(fid_str)
            except ValueError:
                logger.warning(f"无法从文件名中提取FID: {filename}")
                feature_fid = -1
        else:
            logger.warning(f"文件名格式不符合预期: {filename}")
            feature_fid = -1
        
        logger.info(f"开始处理文件: {filename} (FID: {feature_fid})")
        update_progress(file_name=filename)
        
        # 打开TIF文件
        dataset = gdal.Open(tif_path)
        if dataset is None:
            logger.error(f"无法打开TIF文件: {tif_path}")
            return None
        
        # 获取基本信息
        width = dataset.RasterXSize
        height = dataset.RasterYSize
        band = dataset.GetRasterBand(1)
        nodata_value = band.GetNoDataValue()
        
        logger.info(f"文件尺寸: {width}x{height}, 使用分块大小: {chunk_size}x{chunk_size}")
        
        # 初始化像素值计数字典（只统计1-39，不统计0）
        pixel_counts = {i: 0 for i in range(1, 40)}
        total_pixels = 0
        total_chunks = ((width + chunk_size - 1) // chunk_size) * ((height + chunk_size - 1) // chunk_size)
        processed_chunks = 0
        
        # 分块读取和统计
        for y_offset in range(0, height, chunk_size):
            for x_offset in range(0, width, chunk_size):
                # 计算当前块的实际大小
                x_size = min(chunk_size, width - x_offset)
                y_size = min(chunk_size, height - y_offset)
                
                # 读取当前块的数据
                try:
                    chunk_data = band.ReadAsArray(x_offset, y_offset, x_size, y_size)
                    if chunk_data is None:
                        logger.warning(f"无法读取块数据: x={x_offset}, y={y_offset}, w={x_size}, h={y_size}")
                        continue
                    
                    # 创建有效数据掩膜（排除NoData值和0值）
                    if nodata_value is not None:
                        valid_mask = (chunk_data != nodata_value) & (chunk_data != 0)
                    else:
                        valid_mask = (chunk_data != 0)
                    
                    # 统计当前块中的有效像素
                    if np.any(valid_mask):
                        valid_pixels = chunk_data[valid_mask]
                        total_pixels += len(valid_pixels)
                        
                        # 统计各个像素值的个数（只统计1-39）
                        unique_values, counts = np.unique(valid_pixels, return_counts=True)
                        
                        for value, count in zip(unique_values, counts):
                            # 确保像素值在1-39范围内（排除0）
                            if 1 <= value <= 39:
                                pixel_counts[int(value)] += int(count)
                    
                    processed_chunks += 1
                    
                    # 每处理100个块显示一次进度
                    if processed_chunks % 100 == 0 or processed_chunks == total_chunks:
                        progress_percent = (processed_chunks / total_chunks) * 100
                        logger.info(f"  分块进度: {processed_chunks}/{total_chunks} ({progress_percent:.1f}%)")
                    
                except Exception as chunk_error:
                    logger.warning(f"处理块时出错 x={x_offset}, y={y_offset}: {str(chunk_error)}")
                    continue
        
        dataset = None
        
        # 计算1-39像素值的总数
        impervious_pixels = sum(pixel_counts.values())
        
        result = {
            'feature_fid': feature_fid,
            'filename': filename,
            'total_pixels': total_pixels,
            'impervious_pixels': impervious_pixels,
            'pixel_counts': pixel_counts
        }
        
        logger.info(f"文件 {filename} 处理完成: 总有效像素={total_pixels}, 不透水面像素={impervious_pixels}")
        update_progress(completed=True)
        
        return result
        
    except Exception as e:
        logger.error(f"处理TIF文件时出错 {tif_path}: {str(e)}")
        return None

def get_tif_files(input_dir):
    """
    获取输入目录中的所有TIF文件
    
    Args:
        input_dir (str): 输入目录路径
    
    Returns:
        list: TIF文件路径列表
    """
    logger.info(f"正在搜索TIF文件: {input_dir}")
    
    if not os.path.exists(input_dir):
        raise FileNotFoundError(f"输入目录不存在: {input_dir}")
    
    # 搜索所有TIF文件
    tif_pattern = os.path.join(input_dir, "*.tif")
    tif_files = glob.glob(tif_pattern)
    
    # 也搜索TIFF扩展名
    tiff_pattern = os.path.join(input_dir, "*.tiff")
    tiff_files = glob.glob(tiff_pattern)
    
    all_files = tif_files + tiff_files
    
    logger.info(f"找到 {len(all_files)} 个TIF文件")
    
    return sorted(all_files)

def save_results_to_csv(results, output_dir):
    """
    将统计结果保存到CSV文件
    
    Args:
        results (list): 统计结果列表
        output_dir (str): 输出目录
    """
    logger.info("正在保存结果到CSV文件")
    
    # 过滤掉None结果
    valid_results = [r for r in results if r is not None]
    
    if not valid_results:
        logger.warning("没有有效的统计结果")
        return
    
    # 创建DataFrame
    data_rows = []
    
    for result in valid_results:
        row = {
            'feature_fid': result['feature_fid'],
            'filename': result['filename'],
            'total_pixels': result['total_pixels'],
            'impervious_pixels': result['impervious_pixels']
        }
        
        # 添加各个像素值的统计（只统计1-39，不包括0）
        for i in range(1, 40):
            row[f'pixel_value_{i}'] = result['pixel_counts'][i]
        
        data_rows.append(row)
    
    df = pd.DataFrame(data_rows)
    
    # 按feature_fid排序
    df = df.sort_values('feature_fid')
    
    # 保存到CSV文件
    timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')
    csv_filename = f"pixel_count_results_{timestamp}.csv"
    csv_path = os.path.join(output_dir, csv_filename)
    
    df.to_csv(csv_path, index=False, encoding='utf-8-sig')
    
    logger.info(f"结果已保存到: {csv_path}")
    logger.info(f"总共处理了 {len(valid_results)} 个文件")
    
    # 输出统计摘要
    total_impervious = df['impervious_pixels'].sum()
    total_all_pixels = df['total_pixels'].sum()
    
    logger.info("=" * 50)
    logger.info("统计摘要:")
    logger.info(f"处理文件数: {len(valid_results)}")
    logger.info(f"总像素数: {total_all_pixels:,}")
    logger.info(f"不透水面像素数: {total_impervious:,}")
    if total_all_pixels > 0:
        impervious_ratio = (total_impervious / total_all_pixels) * 100
        logger.info(f"不透水面比例: {impervious_ratio:.2f}%")
    logger.info("=" * 50)
    
    # 保存摘要统计
    summary_data = {
        '统计项目': ['处理文件数', '总像素数', '不透水面像素数', '不透水面比例(%)'],
        '数值': [len(valid_results), total_all_pixels, total_impervious, 
                f"{impervious_ratio:.2f}" if total_all_pixels > 0 else "0.00"]
    }
    
    summary_df = pd.DataFrame(summary_data)
    summary_filename = f"pixel_count_summary_{timestamp}.csv"
    summary_path = os.path.join(output_dir, summary_filename)
    summary_df.to_csv(summary_path, index=False, encoding='utf-8-sig')
    
    logger.info(f"统计摘要已保存到: {summary_path}")

def main():
    """
    主函数：统计像素个数
    """
    logger.info("=" * 60)
    logger.info("开始统计像素个数")
    logger.info("=" * 60)
    
    try:
        # 检查输入目录
        if not os.path.exists(INPUT_DIR):
            raise FileNotFoundError(f"输入目录不存在: {INPUT_DIR}")
        
        # 获取所有TIF文件
        tif_files = get_tif_files(INPUT_DIR)
        
        if not tif_files:
            logger.warning(f"在目录 {INPUT_DIR} 中没有找到TIF文件")
            return
        
        # 初始化进度跟踪
        GLOBAL_PROGRESS['total_files'] = len(tif_files)
        GLOBAL_PROGRESS['start_time'] = time.time()
        
        logger.info(f"开始处理 {len(tif_files)} 个TIF文件")
        
        # 使用多进程处理
        num_processes = min(cpu_count(), len(tif_files))
        logger.info(f"使用 {num_processes} 个进程进行并行处理")
        
        with Pool(processes=num_processes) as pool:
            results = pool.map(count_pixels_in_tif, tif_files)
        
        # 保存结果到CSV
        save_results_to_csv(results, OUTPUT_DIR)
        
        # 统计处理结果
        successful_count = sum(1 for result in results if result is not None)
        failed_count = len(results) - successful_count
        
        logger.info("=" * 60)
        logger.info("像素统计完成")
        logger.info(f"总文件数: {len(tif_files)}")
        logger.info(f"成功处理: {successful_count}")
        logger.info(f"处理失败: {failed_count}")
        logger.info(f"输出目录: {OUTPUT_DIR}")
        logger.info("=" * 60)
        
    except Exception as e:
        logger.error(f"程序执行出错: {str(e)}")
        sys.exit(1)

if __name__ == "__main__":
    main()