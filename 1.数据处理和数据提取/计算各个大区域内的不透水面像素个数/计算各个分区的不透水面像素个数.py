# -*- coding: utf-8 -*-
"""
计算各个矢量中每个要素的不同像素值的像素个数
目的：统计非洲各个分区内不透水面像素值（1-39）的分布情况
作者：锐多宝 (ruiduobao)
日期：2025年

功能说明：
1. 读取矢量文件（region.shp）中的每个要素
2. 自动将矢量数据投影转换为与栅格相同的坐标系
3. 对每个要素范围内的栅格数据进行统计
4. 统计像素值1-39的个数（0为空值）
5. 使用分块处理和多进程提高计算效率
6. 使用GDAL矢量栅格化功能替代逐点检查，大幅提升性能
7. 输出结果到CSV文件

性能优化：
- 自动检测并转换矢量投影坐标系，确保与栅格数据一致
- 使用rasterize_vector函数将矢量几何体转换为栅格掩膜
- 避免了低效的逐点空间查询，提高了处理速度
- 保持原有的分块处理机制，防止内存溢出
"""

import os
import sys
import time
import logging
from datetime import datetime
import numpy as np
import pandas as pd
from osgeo import gdal, ogr, osr
from multiprocessing import Pool, cpu_count
from functools import partial
import warnings
warnings.filterwarnings('ignore')

# 配置GDAL
gdal.UseExceptions()
ogr.UseExceptions()

# 输入文件路径
VECTOR_PATH = r"F:\BaiduSyncdisk\论文\非洲城市发展和驱动力分析\制图\非洲各个分区面积增长\所需数据\完整region.shp"
RASTER_PATH = r"F:\BaiduSyncdisk\论文\非洲城市发展和驱动力分析\数据\GISA_不透水面\镶嵌非洲\非洲_不透水面镶嵌_arcgis_等面积.tif"
OUTPUT_DIR = r"F:\BaiduSyncdisk\论文\非洲城市发展和驱动力分析\制图\非洲各个分区面积增长\面积增长统计"

# 移除FID栅格相关代码，使用逐要素裁剪方法

# 全局进度跟踪变量（改进2：添加详细进度信息）
GLOBAL_PROGRESS = {
    'total_features': 0,
    'completed_features': 0,
    'start_time': None,
    'current_feature': None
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

def update_progress(feature_fid=None, completed=False):
    """
    更新全局进度信息并显示详细进度（改进2：添加详细进度信息）
    
    Args:
        feature_fid (int): 当前处理的要素ID
        completed (bool): 是否完成当前要素处理
    """
    if feature_fid is not None:
        GLOBAL_PROGRESS['current_feature'] = feature_fid
    
    if completed:
        GLOBAL_PROGRESS['completed_features'] += 1
    
    # 计算进度百分比
    if GLOBAL_PROGRESS['total_features'] > 0:
        progress_percent = (GLOBAL_PROGRESS['completed_features'] / GLOBAL_PROGRESS['total_features']) * 100
        
        # 计算剩余时间估算
        if GLOBAL_PROGRESS['start_time'] and GLOBAL_PROGRESS['completed_features'] > 0:
            elapsed_time = time.time() - GLOBAL_PROGRESS['start_time']
            avg_time_per_feature = elapsed_time / GLOBAL_PROGRESS['completed_features']
            remaining_features = GLOBAL_PROGRESS['total_features'] - GLOBAL_PROGRESS['completed_features']
            estimated_remaining_time = avg_time_per_feature * remaining_features
            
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
            
            logger.info(f"进度: {GLOBAL_PROGRESS['completed_features']}/{GLOBAL_PROGRESS['total_features']} "
                       f"({progress_percent:.1f}%) - 已用时: {format_time(elapsed_time)} - "
                       f"预计剩余: {format_time(estimated_remaining_time)}")
        else:
            logger.info(f"进度: {GLOBAL_PROGRESS['completed_features']}/{GLOBAL_PROGRESS['total_features']} "
                       f"({progress_percent:.1f}%)")

def get_raster_info(raster_path):
    """
    获取栅格数据的基本信息
    
    Args:
        raster_path (str): 栅格文件路径
    
    Returns:
        dict: 栅格信息字典
    """
    logger.info(f"正在读取栅格信息: {raster_path}")
    
    # 打开栅格数据集
    dataset = gdal.Open(raster_path)
    if dataset is None:
        raise ValueError(f"无法打开栅格文件: {raster_path}")
    
    # 获取栅格基本信息
    raster_info = {
        'width': dataset.RasterXSize,  # 栅格宽度（列数）
        'height': dataset.RasterYSize,  # 栅格高度（行数）
        'bands': dataset.RasterCount,  # 波段数
        'geotransform': dataset.GetGeoTransform(),  # 地理变换参数
        'projection': dataset.GetProjection(),  # 投影信息
        'nodata': dataset.GetRasterBand(1).GetNoDataValue()  # 无效值
    }
    
    logger.info(f"栅格尺寸: {raster_info['width']} x {raster_info['height']}")
    logger.info(f"波段数: {raster_info['bands']}")
    logger.info(f"无效值: {raster_info['nodata']}")
    
    dataset = None  # 关闭数据集
    return raster_info

def get_raster_projection(raster_path):
    """
    获取栅格数据的投影信息
    
    Args:
        raster_path (str): 栅格文件路径
    
    Returns:
        osr.SpatialReference: 栅格的空间参考系统对象
    """
    logger.info(f"正在获取栅格投影信息: {raster_path}")
    
    # 打开栅格数据集
    dataset = gdal.Open(raster_path)
    if dataset is None:
        raise ValueError(f"无法打开栅格文件: {raster_path}")
    
    # 获取投影信息
    projection_wkt = dataset.GetProjection()
    if not projection_wkt:
        raise ValueError(f"栅格文件没有投影信息: {raster_path}")
    
    # 创建空间参考系统对象
    raster_srs = osr.SpatialReference()
    raster_srs.ImportFromWkt(projection_wkt)
    
    logger.info(f"栅格投影: {raster_srs.GetAttrValue('PROJCS') or raster_srs.GetAttrValue('GEOGCS')}")
    
    dataset = None  # 关闭数据集
    return raster_srs

def clip_raster_by_feature(feature_geometry, raster_path, raster_info, feature_fid=None, chunk_size=1024):
    """
    使用要素几何体裁剪栅格数据（按形状裁剪）- 分块处理版本
    
    Args:
        feature_geometry (ogr.Geometry): 要素几何体（已转换为栅格坐标系）
        raster_path (str): 栅格文件路径
        raster_info (dict): 栅格信息字典
        feature_fid (int): 要素FID，用于保存裁剪后的tif文件命名
        chunk_size (int): 分块大小（像素），默认1024
    
    Returns:
        dict: {'pixel_counts': {0-39: count}, 'total_pixels': total}
    """
    logger.debug(f"开始按形状裁剪栅格数据（分块处理，块大小: {chunk_size}x{chunk_size}）")
    
    try:
        # 获取要素边界框
        envelope = feature_geometry.GetEnvelope()  # (minX, maxX, minY, maxY)
        min_x, max_x, min_y, max_y = envelope
        
        logger.debug(f"要素边界框: minX={min_x:.2f}, maxX={max_x:.2f}, minY={min_y:.2f}, maxY={max_y:.2f}")
        
        # 转换为像素坐标
        geotransform = raster_info['geotransform']
        
        # 计算像素坐标范围
        min_pixel_x, max_pixel_y = coord_to_pixel(min_x, max_y, geotransform)
        max_pixel_x, min_pixel_y = coord_to_pixel(max_x, min_y, geotransform)
        
        logger.debug(f"原始像素坐标: min_pixel_x={min_pixel_x}, max_pixel_x={max_pixel_x}, min_pixel_y={min_pixel_y}, max_pixel_y={max_pixel_y}")
        
        # 确保像素坐标顺序正确（处理Y轴可能递减的情况）
        if min_pixel_x > max_pixel_x:
            min_pixel_x, max_pixel_x = max_pixel_x, min_pixel_x
        if min_pixel_y > max_pixel_y:
            min_pixel_y, max_pixel_y = max_pixel_y, min_pixel_y
        
        logger.debug(f"交换后像素坐标: min_pixel_x={min_pixel_x}, max_pixel_x={max_pixel_x}, min_pixel_y={min_pixel_y}, max_pixel_y={max_pixel_y}")
        
        # 确保像素坐标在有效范围内
        min_pixel_x = max(0, min_pixel_x)
        min_pixel_y = max(0, min_pixel_y)
        max_pixel_x = min(raster_info['width'] - 1, max_pixel_x)
        max_pixel_y = min(raster_info['height'] - 1, max_pixel_y)
        
        logger.debug(f"裁剪后像素坐标: min_pixel_x={min_pixel_x}, max_pixel_x={max_pixel_x}, min_pixel_y={min_pixel_y}, max_pixel_y={max_pixel_y}")
        
        # 计算裁剪区域尺寸
        clip_width = max_pixel_x - min_pixel_x + 1
        clip_height = max_pixel_y - min_pixel_y + 1
        
        logger.debug(f"裁剪区域像素坐标: x=[{min_pixel_x}, {max_pixel_x}], y=[{min_pixel_y}, {max_pixel_y}]")
        logger.debug(f"裁剪区域尺寸: {clip_width} x {clip_height}")
        
        if clip_width <= 0 or clip_height <= 0:
            logger.warning(f"裁剪区域尺寸无效: {clip_width} x {clip_height}")
            return {'pixel_counts': {i: 0 for i in range(40)}, 'total_pixels': 0}
        
        # 计算内存使用量估算
        estimated_memory_gb = (clip_width * clip_height * 1) / (1024**3)  # uint8类型
        logger.info(f"要素边界框尺寸: {clip_width} x {clip_height}, 预估内存: {estimated_memory_gb:.2f} GB")
        
        # 创建裁剪后tif文件的输出目录
        clipped_dir = os.path.join(OUTPUT_DIR, "clipped_rasters")
        os.makedirs(clipped_dir, exist_ok=True)
        
        # 如果预估内存超过2GB，使用分块处理
        if estimated_memory_gb > 2.0:
            logger.info(f"使用分块处理，避免内存溢出（预估内存: {estimated_memory_gb:.2f} GB）")
            result = process_feature_in_chunks(feature_geometry, raster_path, raster_info, 
                                             min_pixel_x, min_pixel_y, max_pixel_x, max_pixel_y, chunk_size, feature_fid)
        else:
            # 对于小区域，使用原有的一次性处理方法
            logger.debug(f"区域较小，使用一次性处理（预估内存: {estimated_memory_gb:.2f} GB）")
            result = process_feature_directly(feature_geometry, raster_path, raster_info, 
                                            min_pixel_x, min_pixel_y, max_pixel_x, max_pixel_y, feature_fid)
        
        # 保存裁剪后的tif文件（如果提供了feature_fid）
        if feature_fid is not None and result['total_pixels'] > 0:
            save_clipped_raster(feature_geometry, raster_path, raster_info, 
                              min_pixel_x, min_pixel_y, max_pixel_x, max_pixel_y, 
                              feature_fid, clipped_dir)
        
        return result
        
    except Exception as e:
        logger.error(f"裁剪栅格时出错: {str(e)}")
        return {'pixel_counts': {i: 0 for i in range(40)}, 'total_pixels': 0}

def process_feature_in_chunks(feature_geometry, raster_path, raster_info, min_pixel_x, min_pixel_y, max_pixel_x, max_pixel_y, chunk_size, feature_fid=None):
    """
    分块处理大要素，避免内存溢出
    
    Args:
        feature_geometry (ogr.Geometry): 要素几何体
        raster_path (str): 栅格文件路径
        raster_info (dict): 栅格信息字典
        min_pixel_x, min_pixel_y, max_pixel_x, max_pixel_y (int): 像素坐标范围
        chunk_size (int): 分块大小
    
    Returns:
        dict: {'pixel_counts': {0-39: count}, 'total_pixels': total}
    """
    logger.info(f"开始分块处理要素，块大小: {chunk_size}x{chunk_size}")
    
    # 初始化像素值计数字典
    total_pixel_counts = {i: 0 for i in range(40)}
    total_pixels = 0
    
    # 打开栅格数据集
    dataset = gdal.Open(raster_path)
    if dataset is None:
        logger.error(f"无法打开栅格文件: {raster_path}")
        return {'pixel_counts': total_pixel_counts, 'total_pixels': total_pixels}
    
    band = dataset.GetRasterBand(1)
    geotransform = raster_info['geotransform']
    
    # 计算分块数量
    clip_width = max_pixel_x - min_pixel_x + 1
    clip_height = max_pixel_y - min_pixel_y + 1
    
    chunks_x = (clip_width + chunk_size - 1) // chunk_size
    chunks_y = (clip_height + chunk_size - 1) // chunk_size
    total_chunks = chunks_x * chunks_y
    
    logger.info(f"总共需要处理 {total_chunks} 个块 ({chunks_x} x {chunks_y})")
    
    processed_chunks = 0
    
    # 逐块处理
    for chunk_y in range(chunks_y):
        for chunk_x in range(chunks_x):
            # 计算当前块的像素坐标范围
            chunk_min_x = min_pixel_x + chunk_x * chunk_size
            chunk_min_y = min_pixel_y + chunk_y * chunk_size
            chunk_max_x = min(chunk_min_x + chunk_size - 1, max_pixel_x)
            chunk_max_y = min(chunk_min_y + chunk_size - 1, max_pixel_y)
            
            chunk_width = chunk_max_x - chunk_min_x + 1
            chunk_height = chunk_max_y - chunk_min_y + 1
            
            if chunk_width <= 0 or chunk_height <= 0:
                continue
            
            try:
                # 读取当前块的数据
                chunk_data = band.ReadAsArray(chunk_min_x, chunk_min_y, chunk_width, chunk_height)
                if chunk_data is None:
                    logger.warning(f"无法读取块 ({chunk_x}, {chunk_y}) 的数据")
                    continue
                
                # 创建当前块的地理变换参数
                chunk_geotransform = list(geotransform)
                chunk_geotransform[0] = geotransform[0] + chunk_min_x * geotransform[1] + chunk_min_y * geotransform[2]
                chunk_geotransform[3] = geotransform[3] + chunk_min_x * geotransform[4] + chunk_min_y * geotransform[5]
                
                # 创建当前块的要素掩膜
                chunk_mask = rasterize_vector(
                    feature_geometry,
                    tuple(chunk_geotransform),
                    chunk_width,
                    chunk_height,
                    raster_info['projection']
                )
                
                if chunk_mask is None:
                    logger.warning(f"无法创建块 ({chunk_x}, {chunk_y}) 的掩膜")
                    continue
                
                # 统计当前块中的像素值
                chunk_result = count_pixels_in_chunk_data(chunk_data, chunk_mask, raster_info.get('nodata'))
                
                # 累加到总计数中
                for pixel_value, count in chunk_result['pixel_counts'].items():
                    total_pixel_counts[pixel_value] += count
                total_pixels += chunk_result['total_pixels']
                
                processed_chunks += 1
                
                # 每处理10个块输出一次进度
                if processed_chunks % 10 == 0:
                    progress = (processed_chunks / total_chunks) * 100
                    logger.info(f"分块处理进度: {processed_chunks}/{total_chunks} ({progress:.1f}%)")
                
            except Exception as e:
                logger.warning(f"处理块 ({chunk_x}, {chunk_y}) 时出错: {str(e)}")
                continue
    
    dataset = None
    
    logger.info(f"分块处理完成，总共处理了 {processed_chunks}/{total_chunks} 个块，有效像素数: {total_pixels}")
    
    # 保存裁剪后的tif文件（如果提供了feature_fid）
    if feature_fid is not None and total_pixels > 0:
        clipped_dir = os.path.join(OUTPUT_DIR, "clipped_rasters")
        os.makedirs(clipped_dir, exist_ok=True)
        save_clipped_raster(feature_geometry, raster_path, raster_info, 
                          min_pixel_x, min_pixel_y, max_pixel_x, max_pixel_y, 
                          feature_fid, clipped_dir)
    
    return {'pixel_counts': total_pixel_counts, 'total_pixels': total_pixels}

def process_feature_directly(feature_geometry, raster_path, raster_info, min_pixel_x, min_pixel_y, max_pixel_x, max_pixel_y, feature_fid=None):
    """
    直接处理小要素（一次性加载）
    
    Args:
        feature_geometry (ogr.Geometry): 要素几何体
        raster_path (str): 栅格文件路径
        raster_info (dict): 栅格信息字典
        min_pixel_x, min_pixel_y, max_pixel_x, max_pixel_y (int): 像素坐标范围
    
    Returns:
        dict: {'pixel_counts': {0-39: count}, 'total_pixels': total}
    """
    logger.debug(f"直接处理小要素")
    
    try:
        # 计算裁剪区域尺寸
        clip_width = max_pixel_x - min_pixel_x + 1
        clip_height = max_pixel_y - min_pixel_y + 1
        
        # 打开栅格数据集
        dataset = gdal.Open(raster_path)
        if dataset is None:
            logger.error(f"无法打开栅格文件: {raster_path}")
            return {'pixel_counts': {i: 0 for i in range(40)}, 'total_pixels': 0}
        
        band = dataset.GetRasterBand(1)
        geotransform = raster_info['geotransform']
        
        # 读取裁剪区域的数据
        clipped_data = band.ReadAsArray(min_pixel_x, min_pixel_y, clip_width, clip_height)
        if clipped_data is None:
            logger.error(f"无法读取栅格数据")
            dataset = None
            return {'pixel_counts': {i: 0 for i in range(40)}, 'total_pixels': 0}
        
        # 创建裁剪区域的地理变换参数
        clip_geotransform = list(geotransform)
        clip_geotransform[0] = geotransform[0] + min_pixel_x * geotransform[1] + min_pixel_y * geotransform[2]
        clip_geotransform[3] = geotransform[3] + min_pixel_x * geotransform[4] + min_pixel_y * geotransform[5]
        
        # 创建要素掩膜
        mask = rasterize_vector(
            feature_geometry,
            tuple(clip_geotransform),
            clip_width,
            clip_height,
            raster_info['projection']
        )
        
        if mask is None:
            logger.error(f"创建要素掩膜失败")
            dataset = None
            return {'pixel_counts': {i: 0 for i in range(40)}, 'total_pixels': 0}
        
        # 统计像素值
        result = count_pixels_in_chunk_data(clipped_data, mask, raster_info.get('nodata'))
        
        # 保存裁剪后的tif文件（如果提供了feature_fid）
        if feature_fid is not None and result['total_pixels'] > 0:
            clipped_dir = os.path.join(OUTPUT_DIR, "clipped_rasters")
            os.makedirs(clipped_dir, exist_ok=True)
            save_clipped_raster(feature_geometry, raster_path, raster_info, 
                              min_pixel_x, min_pixel_y, max_pixel_x, max_pixel_y, 
                              feature_fid, clipped_dir)
        
        dataset = None
        return result
        
    except Exception as e:
        logger.error(f"直接处理要素时出错: {str(e)}")
        return {'pixel_counts': {i: 0 for i in range(40)}, 'total_pixels': 0}

def count_pixels_in_chunk_data(chunk_data, chunk_mask, raster_nodata=None):
    """
    统计块数据中各像素值的个数
    
    Args:
        chunk_data (numpy.ndarray): 块栅格数据
        chunk_mask (numpy.ndarray): 块掩膜（1表示要素内，0表示要素外）
        raster_nodata: 栅格无效值
    
    Returns:
        dict: {'pixel_counts': {0-39: count}, 'total_pixels': total}
    """
    # 初始化像素值计数字典（0-39）
    pixel_counts = {i: 0 for i in range(40)}
    total_pixels = 0
    
    if chunk_data is None or chunk_mask is None:
        return {'pixel_counts': pixel_counts, 'total_pixels': total_pixels}
    
    # 只统计掩膜内的像素
    valid_mask = (chunk_mask == 1)
    if not np.any(valid_mask):
        return {'pixel_counts': pixel_counts, 'total_pixels': total_pixels}
    
    # 提取要素内的像素值
    feature_pixels = chunk_data[valid_mask]
    total_pixels = len(feature_pixels)
    
    if total_pixels == 0:
        return {'pixel_counts': pixel_counts, 'total_pixels': total_pixels}
    
    # 统计各个像素值的分布
    for pixel_value in feature_pixels:
        # 处理无效值
        if raster_nodata is not None and pixel_value == raster_nodata:
            pixel_counts[0] += 1  # 无效值计入0
        elif pixel_value == -9999 or pixel_value == -32768:
            pixel_counts[0] += 1  # 常见无效值计入0
        elif 0 <= pixel_value <= 39:
            pixel_counts[int(pixel_value)] += 1
        # 超出范围的值不统计
    
    return {'pixel_counts': pixel_counts, 'total_pixels': total_pixels}

def count_pixels_in_clipped_data(clipped_data, mask, raster_nodata=None):
    """
    统计裁剪后数据中各像素值的个数
    
    Args:
        clipped_data (numpy.ndarray): 裁剪后的栅格数据
        mask (numpy.ndarray): 要素掩膜（1表示要素内，0表示要素外）
        raster_nodata: 栅格无效值
    
    Returns:
        dict: {'pixel_counts': {0-39: count}, 'total_pixels': total}
    """
    logger.debug(f"开始统计裁剪数据中的像素值")
    
    try:
        # 初始化像素值计数字典（0-39）
        pixel_counts = {i: 0 for i in range(40)}
        total_pixels = 0
        
        if clipped_data is None or mask is None:
            logger.warning("裁剪数据或掩膜为空")
            return {'pixel_counts': pixel_counts, 'total_pixels': total_pixels}
        
        # 只统计掩膜内的像素
        valid_mask = (mask == 1)
        if not np.any(valid_mask):
            logger.warning("掩膜内没有有效像素")
            return {'pixel_counts': pixel_counts, 'total_pixels': total_pixels}
        
        # 提取要素内的像素值
        feature_pixels = clipped_data[valid_mask]
        
        # 过滤掉NaN值（由掩膜操作产生）
        feature_pixels = feature_pixels[~np.isnan(feature_pixels)]
        
        total_pixels = len(feature_pixels)
        logger.debug(f"要素内有效像素数: {total_pixels}")
        
        if total_pixels == 0:
            logger.warning("要素内没有有效像素值")
            return {'pixel_counts': pixel_counts, 'total_pixels': total_pixels}
        
        # 统计各个像素值的分布
        for pixel_value in feature_pixels:
            # 处理无效值
            if raster_nodata is not None and pixel_value == raster_nodata:
                pixel_counts[0] += 1  # 无效值计入0
            elif pixel_value == -9999 or pixel_value == -32768:
                pixel_counts[0] += 1  # 常见无效值计入0
            elif 0 <= pixel_value <= 39:
                pixel_counts[int(pixel_value)] += 1
            # 超出范围的值不统计
        
        # 输出统计摘要
        non_zero_counts = {k: v for k, v in pixel_counts.items() if v > 0}
        if non_zero_counts:
            logger.debug(f"像素值分布: {non_zero_counts}")
        else:
            logger.warning("所有像素值统计都为0")
        
        return {
            'pixel_counts': pixel_counts,
            'total_pixels': total_pixels
        }
        
    except Exception as e:
        logger.error(f"统计像素值时出错: {str(e)}")
        return {
            'pixel_counts': {i: 0 for i in range(40)},
            'total_pixels': 0
        }

def get_vector_features(vector_path, raster_path):
    """
    获取矢量要素信息，并将投影转换为与栅格相同的坐标系
    
    Args:
        vector_path (str): 矢量文件路径
        raster_path (str): 栅格文件路径（用于获取目标投影）
    
    Returns:
        list: 要素信息列表（已转换为栅格投影坐标系）
    """
    logger.info(f"正在读取矢量要素: {vector_path}")
    
    # 获取栅格的投影信息
    raster_srs = get_raster_projection(raster_path)
    
    # 打开矢量数据集
    driver = ogr.GetDriverByName('ESRI Shapefile')
    dataset = driver.Open(vector_path, 0)  # 只读模式
    if dataset is None:
        raise ValueError(f"无法打开矢量文件: {vector_path}")
    
    # 获取图层
    layer = dataset.GetLayer()
    feature_count = layer.GetFeatureCount()
    logger.info(f"矢量要素总数: {feature_count}")
    
    # 获取矢量的投影信息
    vector_srs = layer.GetSpatialRef()
    if vector_srs is None:
        logger.warning("矢量文件没有投影信息，假设为WGS84地理坐标系")
        vector_srs = osr.SpatialReference()
        vector_srs.ImportFromEPSG(4326)  # WGS84
    
    logger.info(f"矢量投影: {vector_srs.GetAttrValue('PROJCS') or vector_srs.GetAttrValue('GEOGCS')}")
    
    # 创建坐标转换对象
    coord_transform = None
    if not vector_srs.IsSame(raster_srs):
        logger.info("矢量和栅格投影不同，创建坐标转换对象")
        coord_transform = osr.CoordinateTransformation(vector_srs, raster_srs)
    else:
        logger.info("矢量和栅格投影相同，无需转换")
    
    # 获取要素信息
    features_info = []
    layer.ResetReading()  # 重置读取指针
    
    for i, feature in enumerate(layer):
        # 获取要素ID和几何体
        fid = feature.GetFID()  # 要素ID
        geometry = feature.GetGeometryRef()  # 几何体
        
        if geometry is None:
            logger.warning(f"要素 {fid} 没有几何体，跳过")
            continue
        
        # 克隆几何体以避免修改原始数据
        transformed_geometry = geometry.Clone()
        
        # 如果需要投影转换，则进行转换
        if coord_transform is not None:
            try:
                # 执行坐标转换
                transformed_geometry.Transform(coord_transform)
                logger.debug(f"要素 {fid} 投影转换成功")
            except Exception as e:
                logger.error(f"要素 {fid} 投影转换失败: {str(e)}")
                continue
        
        # 获取转换后的边界框
        envelope = transformed_geometry.GetEnvelope()  # (minX, maxX, minY, maxY)
        
        # 获取属性字段
        attributes = {}
        for j in range(feature.GetFieldCount()):
            field_def = feature.GetFieldDefnRef(j)
            field_name = field_def.GetName()
            field_value = feature.GetField(j)
            attributes[field_name] = field_value
        
        features_info.append({
            'fid': fid,
            'geometry_wkt': transformed_geometry.ExportToWkt(),  # 转换后的几何体WKT格式
            'envelope': envelope,  # 转换后的边界框
            'attributes': attributes
        })
        
        if (i + 1) % 10 == 0:
            logger.info(f"已读取并转换 {i + 1}/{feature_count} 个要素")
    
    dataset = None  # 关闭数据集
    logger.info(f"成功读取并转换 {len(features_info)} 个有效要素到栅格投影坐标系")
    return features_info

def pixel_to_coord(pixel_x, pixel_y, geotransform):
    """
    将像素坐标转换为地理坐标
    
    Args:
        pixel_x (int): 像素X坐标
        pixel_y (int): 像素Y坐标
        geotransform (tuple): 地理变换参数
    
    Returns:
        tuple: (地理X坐标, 地理Y坐标)
    """
    geo_x = geotransform[0] + pixel_x * geotransform[1] + pixel_y * geotransform[2]
    geo_y = geotransform[3] + pixel_x * geotransform[4] + pixel_y * geotransform[5]
    return geo_x, geo_y

def save_clipped_raster(feature_geometry, raster_path, raster_info, min_pixel_x, min_pixel_y, max_pixel_x, max_pixel_y, feature_fid, output_dir):
    """
    保存裁剪后的栅格数据为tif文件
    
    Args:
        feature_geometry (ogr.Geometry): 要素几何体
        raster_path (str): 原始栅格文件路径
        raster_info (dict): 栅格信息字典
        min_pixel_x, min_pixel_y, max_pixel_x, max_pixel_y (int): 像素坐标范围
        feature_fid (int): 要素FID
        output_dir (str): 输出目录
    """
    try:
        logger.info(f"开始保存要素 {feature_fid} 的裁剪栅格")
        
        # 计算裁剪区域尺寸
        clip_width = max_pixel_x - min_pixel_x + 1
        clip_height = max_pixel_y - min_pixel_y + 1
        
        # 打开原始栅格数据集
        dataset = gdal.Open(raster_path)
        if dataset is None:
            logger.error(f"无法打开栅格文件: {raster_path}")
            return
        
        band = dataset.GetRasterBand(1)
        geotransform = raster_info['geotransform']
        
        # 读取裁剪区域的数据
        clipped_data = band.ReadAsArray(min_pixel_x, min_pixel_y, clip_width, clip_height)
        if clipped_data is None:
            logger.error(f"无法读取栅格数据")
            dataset = None
            return
        
        # 创建裁剪区域的地理变换参数
        clip_geotransform = list(geotransform)
        clip_geotransform[0] = geotransform[0] + min_pixel_x * geotransform[1] + min_pixel_y * geotransform[2]
        clip_geotransform[3] = geotransform[3] + min_pixel_x * geotransform[4] + min_pixel_y * geotransform[5]
        
        # 创建要素掩膜
        mask = rasterize_vector(
            feature_geometry,
            tuple(clip_geotransform),
            clip_width,
            clip_height,
            raster_info['projection']
        )
        
        if mask is None:
            logger.error(f"创建要素掩膜失败")
            dataset = None
            return
        
        # 应用掩膜，将要素外的像素设置为无效值
        masked_data = clipped_data.copy()
        nodata_value = raster_info.get('nodata', -9999)
        masked_data[mask == 0] = nodata_value
        
        # 创建输出文件路径
        output_filename = f"feature_{feature_fid}_clipped.tif"
        output_path = os.path.join(output_dir, output_filename)
        
        # 创建输出栅格文件
        driver = gdal.GetDriverByName('GTiff')
        output_dataset = driver.Create(
            output_path,
            clip_width,
            clip_height,
            1,  # 波段数
            band.DataType
        )
        
        if output_dataset is None:
            logger.error(f"无法创建输出文件: {output_path}")
            dataset = None
            return
        
        # 设置地理变换参数和投影信息
        output_dataset.SetGeoTransform(clip_geotransform)
        output_dataset.SetProjection(raster_info['projection'])
        
        # 写入数据
        output_band = output_dataset.GetRasterBand(1)
        output_band.WriteArray(masked_data)
        output_band.SetNoDataValue(nodata_value)
        
        # 关闭数据集
        output_dataset = None
        dataset = None
        
        logger.info(f"要素 {feature_fid} 的裁剪栅格已保存到: {output_path}")
        
    except Exception as e:
        logger.error(f"保存裁剪栅格时出错: {str(e)}")

def coord_to_pixel(geo_x, geo_y, geotransform):
    """
    将地理坐标转换为像素坐标
    
    Args:
        geo_x (float): 地理X坐标
        geo_y (float): 地理Y坐标
        geotransform (tuple): 地理变换参数
    
    Returns:
        tuple: (像素X坐标, 像素Y坐标)
    """
    det = geotransform[1] * geotransform[5] - geotransform[2] * geotransform[4]
    pixel_x = int((geotransform[5] * (geo_x - geotransform[0]) - geotransform[2] * (geo_y - geotransform[3])) / det)
    pixel_y = int((geotransform[1] * (geo_y - geotransform[3]) - geotransform[4] * (geo_x - geotransform[0])) / det)
    return pixel_x, pixel_y

def rasterize_vector(geometry, geotransform, width, height, projection_wkt=None):
    """
    将矢量几何体栅格化为掩膜数组
    使用GDAL的栅格化功能，比逐点检查效率更高
    
    Args:
        geometry (ogr.Geometry): OGR几何体对象
        geotransform (tuple): 地理变换参数
        width (int): 栅格宽度（像素数）
        height (int): 栅格高度（像素数）
        projection_wkt (str): 投影信息的WKT格式字符串
    
    Returns:
        numpy.ndarray: 二值掩膜数组，1表示在要素内，0表示在要素外
    """
    logger.debug(f"栅格化参数: width={width}, height={height}, geotransform={geotransform}")
    
    # 创建内存中的栅格数据集
    mem_driver = gdal.GetDriverByName('MEM')
    mem_dataset = mem_driver.Create('', width, height, 1, gdal.GDT_Byte)
    
    # 设置地理变换参数和投影信息
    mem_dataset.SetGeoTransform(geotransform)
    if projection_wkt:
        mem_dataset.SetProjection(projection_wkt)
    
    # 获取栅格波段
    mem_band = mem_dataset.GetRasterBand(1)
    mem_band.Fill(0)  # 初始化为0
    
    # 创建空间参考系统对象
    srs = None
    if projection_wkt:
        srs = osr.SpatialReference()
        srs.ImportFromWkt(projection_wkt)
    
    # 创建内存中的矢量数据集
    mem_vector_driver = ogr.GetDriverByName('Memory')
    mem_vector_dataset = mem_vector_driver.CreateDataSource('')
    # 创建图层时设置空间参考系统
    mem_layer = mem_vector_dataset.CreateLayer('temp', srs=srs, geom_type=ogr.wkbPolygon)
    
    # 创建要素并添加几何体
    feature_def = mem_layer.GetLayerDefn()
    mem_feature = ogr.Feature(feature_def)
    mem_feature.SetGeometry(geometry)
    mem_layer.CreateFeature(mem_feature)
    
    logger.debug(f"矢量图层要素数: {mem_layer.GetFeatureCount()}")
    
    # 执行栅格化：将矢量要素栅格化到栅格数据集中
    # burn_values=[1] 表示要素内的像素值设为1
    result = gdal.RasterizeLayer(mem_dataset, [1], mem_layer, burn_values=[1])
    logger.debug(f"栅格化执行结果: {result}")
    
    # 读取栅格化结果
    mask_array = mem_band.ReadAsArray()
    
    if mask_array is not None:
        valid_pixels = np.sum(mask_array > 0)
        logger.debug(f"栅格化结果: 总像素={mask_array.size}, 有效像素={valid_pixels}")
    else:
        logger.error("栅格化结果为空")
    
    # 清理内存
    mem_dataset = None
    mem_vector_dataset = None
    
    return mask_array.astype(bool) if mask_array is not None else np.zeros((height, width), dtype=bool)

def count_pixels_in_feature(args):
    """
    统计单个要素范围内的像素值分布
    使用要素裁剪方法，直接对裁剪后的栅格进行统计
    
    Args:
        args (tuple): (feature_info, raster_path, raster_info)
            - feature_info (dict): 要素信息字典
            - raster_path (str): 栅格文件路径
            - raster_info (dict): 栅格信息字典
    
    Returns:
        dict: 统计结果字典
    """
    feature_info, raster_path, raster_info = args
    
    logger.info(f"开始处理要素 {feature_info['fid']}")
    logger.debug(f"要素边界框: {feature_info['envelope']}")
    
    try:
        # 从WKT创建几何体对象
        geometry = ogr.CreateGeometryFromWkt(feature_info['geometry_wkt'])
        if geometry is None:
            raise ValueError(f"无法从WKT创建几何体: {feature_info['geometry_wkt'][:100]}...")
        
        logger.debug(f"几何体类型: {geometry.GetGeometryName()}")
        
        # 使用新的分块裁剪方法，直接返回像素统计结果
        pixel_stats = clip_raster_by_feature(geometry, raster_path, raster_info)
        
        if pixel_stats['total_pixels'] == 0:
            logger.warning(f"要素 {feature_info['fid']} 裁剪失败或没有有效像素")
            return {
                'fid': feature_info['fid'],
                'attributes': feature_info['attributes'],
                'pixel_counts': {i: 0 for i in range(40)},
                'total_pixels': 0,
                'error': "裁剪失败或没有有效像素"
            }
        
        pixel_counts = pixel_stats['pixel_counts']
        total_pixels = pixel_stats['total_pixels']
        
        # 输出最终统计结果
        logger.info(f"要素 {feature_info['fid']} 处理完成，总像素数: {total_pixels}")
        non_zero_counts = {k: v for k, v in pixel_counts.items() if v > 0}
        if non_zero_counts:
            logger.info(f"要素 {feature_info['fid']} 非零像素值统计: {non_zero_counts}")
        else:
            logger.warning(f"要素 {feature_info['fid']} 所有像素值统计都为0")
        
        return {
            'fid': feature_info['fid'],
            'attributes': feature_info['attributes'],
            'pixel_counts': pixel_counts,
            'total_pixels': total_pixels,
            'error': None
        }
        
    except Exception as e:
        logger.error(f"处理要素时发生错误: {str(e)}")
        return {
            'fid': feature_info['fid'],
            'attributes': feature_info['attributes'],
            'pixel_counts': {i: 0 for i in range(40)},
            'total_pixels': 0,
            'error': str(e)
        }

def main():
    """
    主函数：执行像素统计分析
    """
    start_time = time.time()
    logger.info("开始执行像素统计分析")
    logger.info(f"矢量文件: {VECTOR_PATH}")
    logger.info(f"栅格文件: {RASTER_PATH}")
    logger.info(f"输出目录: {OUTPUT_DIR}")
    
    try:
        # 检查输入文件是否存在
        if not os.path.exists(VECTOR_PATH):
            raise FileNotFoundError(f"矢量文件不存在: {VECTOR_PATH}")
        if not os.path.exists(RASTER_PATH):
            raise FileNotFoundError(f"栅格文件不存在: {RASTER_PATH}")
        
        # 获取栅格信息
        raster_info = get_raster_info(RASTER_PATH)
        
        # 获取矢量要素（自动转换为栅格投影坐标系）
        features_info = get_vector_features(VECTOR_PATH, RASTER_PATH)
        
        if not features_info:
            logger.error("没有找到有效的矢量要素")
            return
        
        # 初始化全局进度跟踪（改进2：添加进度信息）
        GLOBAL_PROGRESS['total_features'] = len(features_info)
        GLOBAL_PROGRESS['completed_features'] = 0
        GLOBAL_PROGRESS['start_time'] = time.time()
        
        # 使用逐要素裁剪方法进行像素统计
        logger.info("使用逐要素裁剪方法进行像素统计")
        
        # 准备多进程参数
        process_args = [(feature, RASTER_PATH, raster_info) for feature in features_info]
        
        # 确定进程数（使用CPU核心数，但不超过要素数量）
        num_processes = min(cpu_count(), len(features_info))
        logger.info(f"使用 {num_processes} 个进程进行并行计算")
        
        # 多进程处理
        logger.info("开始多进程像素统计...")
        with Pool(processes=num_processes) as pool:
            results = pool.map(count_pixels_in_feature, process_args)
        
        # 处理结果
        logger.info("正在整理统计结果...")
        
        # 准备输出数据
        output_data = []
        error_count = 0
        
        for result in results:
            if result['error']:
                logger.error(f"要素 {result['fid']} 处理出错: {result['error']}")
                error_count += 1
                continue
            
            # 构建输出行
            row = {
                'FID': result['fid'],
                'Total_Pixels': result['total_pixels']
            }
            
            # 添加属性字段
            for attr_name, attr_value in result['attributes'].items():
                row[f'Attr_{attr_name}'] = attr_value
            
            # 添加像素计数（1-39，跳过0值）
            for pixel_value in range(1, 40):
                row[f'Pixel_Value_{pixel_value}'] = result['pixel_counts'][pixel_value]
            
            # 添加空值计数
            row['Pixel_Value_0_NoData'] = result['pixel_counts'][0]
            
            output_data.append(row)
        
        # 创建DataFrame并保存
        if output_data:
            df = pd.DataFrame(output_data)
            
            # 生成输出文件名
            timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')
            output_file = os.path.join(OUTPUT_DIR, f'pixel_statistics_{timestamp}.csv')
            
            # 保存CSV文件
            df.to_csv(output_file, index=False, encoding='utf-8-sig')
            logger.info(f"结果已保存到: {output_file}")
            
            # 输出统计摘要
            logger.info("=== 统计摘要 ===")
            logger.info(f"成功处理要素数: {len(output_data)}")
            logger.info(f"处理失败要素数: {error_count}")
            logger.info(f"总像素数统计: {df['Total_Pixels'].sum():,}")
            
            # 输出各像素值的总计
            for pixel_value in range(1, 40):
                col_name = f'Pixel_Value_{pixel_value}'
                if col_name in df.columns:
                    total_count = df[col_name].sum()
                    if total_count > 0:
                        logger.info(f"像素值 {pixel_value} 总计: {total_count:,}")
            
            # 空值统计
            if 'Pixel_Value_0_NoData' in df.columns:
                nodata_total = df['Pixel_Value_0_NoData'].sum()
                logger.info(f"空值像素总计: {nodata_total:,}")
        
        else:
            logger.error("没有成功处理任何要素")
        
    except Exception as e:
        logger.error(f"程序执行出错: {str(e)}")
        raise
    
    finally:
        # 计算总耗时
        end_time = time.time()
        total_time = end_time - start_time
        logger.info(f"程序执行完成，总耗时: {total_time:.2f} 秒")

if __name__ == '__main__':
    main()
