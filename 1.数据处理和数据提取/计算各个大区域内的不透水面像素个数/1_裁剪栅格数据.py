# -*- coding: utf-8 -*-
"""
裁剪栅格数据脚本
目的：根据矢量文件中的每个要素裁剪栅格数据并保存为TIF文件
作者：锐多宝 (ruiduobao)
日期：2025年

功能说明：
1. 读取矢量文件（region.shp）中的每个要素
2. 自动将矢量数据投影转换为与栅格相同的坐标系
3. 对每个要素范围内的栅格数据进行裁剪
4. 将裁剪后的栅格数据保存为TIF文件
5. 使用分块处理和多进程提高计算效率
6. 保持地理变换参数和投影信息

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
from osgeo import gdal, ogr, osr
from multiprocessing import Pool, cpu_count
from functools import partial
import warnings
warnings.filterwarnings('ignore')

# 配置GDAL
gdal.UseExceptions()
ogr.UseExceptions()

# 输入文件路径
VECTOR_PATH = r"F:\BaiduSyncdisk\论文\非洲城市发展和驱动力分析\制图\非洲各个分区面积增长\所需数据\完整region2.shp"
RASTER_PATH = r"F:\BaiduSyncdisk\论文\非洲城市发展和驱动力分析\数据\GISA_不透水面\镶嵌非洲\非洲_不透水面镶嵌_arcgis_等面积.tif"
OUTPUT_DIR = r"F:\BaiduSyncdisk\论文\非洲城市发展和驱动力分析\制图\非洲各个分区面积增长\面积增长统计"

# 全局进度跟踪变量
GLOBAL_PROGRESS = {
    'total_features': 0,
    'completed_features': 0,
    'start_time': None,
    'current_feature': None
}

# 创建输出目录
os.makedirs(OUTPUT_DIR, exist_ok=True)

# 设置日志
log_file = os.path.join(OUTPUT_DIR, f"clip_raster_log_{datetime.now().strftime('%Y%m%d_%H%M%S')}.txt")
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
    更新全局进度信息并显示详细进度
    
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

def coord_to_pixel(x, y, geotransform):
    """
    将地理坐标转换为像素坐标
    
    Args:
        x, y (float): 地理坐标
        geotransform (tuple): GDAL地理变换参数
    
    Returns:
        tuple: (pixel_x, pixel_y) 像素坐标
    """
    # GDAL地理变换参数：[左上角X, 像素宽度, 旋转参数, 左上角Y, 旋转参数, 像素高度(负值)]
    pixel_x = int((x - geotransform[0]) / geotransform[1])
    pixel_y = int((y - geotransform[3]) / geotransform[5])
    return pixel_x, pixel_y

def pixel_to_coord(pixel_x, pixel_y, geotransform):
    """
    将像素坐标转换为地理坐标
    
    Args:
        pixel_x, pixel_y (int): 像素坐标
        geotransform (tuple): GDAL地理变换参数
    
    Returns:
        tuple: (x, y) 地理坐标
    """
    x = geotransform[0] + pixel_x * geotransform[1] + pixel_y * geotransform[2]
    y = geotransform[3] + pixel_x * geotransform[4] + pixel_y * geotransform[5]
    return x, y

def rasterize_vector(geometry, geotransform, width, height, projection):
    """
    将矢量几何体栅格化为掩膜
    
    Args:
        geometry (ogr.Geometry): 矢量几何体
        geotransform (tuple): 地理变换参数
        width (int): 栅格宽度
        height (int): 栅格高度
        projection (str): 投影信息WKT字符串
    
    Returns:
        numpy.ndarray: 掩膜数组（1表示要素内，0表示要素外）
    """
    try:
        # 创建内存中的栅格数据集
        driver = gdal.GetDriverByName('MEM')
        mask_dataset = driver.Create('', width, height, 1, gdal.GDT_Byte)
        mask_dataset.SetGeoTransform(geotransform)
        mask_dataset.SetProjection(projection)
        
        # 创建内存中的矢量数据集
        vector_driver = ogr.GetDriverByName('Memory')
        vector_dataset = vector_driver.CreateDataSource('')
        
        # 创建空间参考系统
        srs = osr.SpatialReference()
        srs.ImportFromWkt(projection)
        
        # 创建图层
        layer = vector_dataset.CreateLayer('temp', srs, ogr.wkbPolygon)
        
        # 创建要素
        feature_defn = layer.GetLayerDefn()
        feature = ogr.Feature(feature_defn)
        feature.SetGeometry(geometry)
        layer.CreateFeature(feature)
        
        # 栅格化
        gdal.RasterizeLayer(mask_dataset, [1], layer, burn_values=[1])
        
        # 读取掩膜数据
        mask_band = mask_dataset.GetRasterBand(1)
        mask_array = mask_band.ReadAsArray()
        
        # 清理资源
        mask_dataset = None
        vector_dataset = None
        feature = None
        
        return mask_array
        
    except Exception as e:
        logger.error(f"栅格化矢量时出错: {str(e)}")
        return None

def save_clipped_raster(feature_geometry, raster_path, raster_info, min_pixel_x, min_pixel_y, max_pixel_x, max_pixel_y, feature_fid, output_dir, max_memory_gb=40.0):
    """
    保存裁剪后的栅格数据为TIF文件（支持分块处理大数据）
    
    Args:
        feature_geometry (ogr.Geometry): 要素几何体
        raster_path (str): 原始栅格文件路径
        raster_info (dict): 栅格信息字典
        min_pixel_x, min_pixel_y, max_pixel_x, max_pixel_y (int): 像素坐标范围
        feature_fid (int): 要素FID
        output_dir (str): 输出目录
        max_memory_gb (float): 最大内存使用量（GB），默认8GB
    """
    try:
        # 计算裁剪区域尺寸
        clip_width = max_pixel_x - min_pixel_x + 1
        clip_height = max_pixel_y - min_pixel_y + 1
        
        if clip_width <= 0 or clip_height <= 0:
            logger.warning(f"要素 {feature_fid} 的裁剪区域尺寸无效: {clip_width} x {clip_height}")
            return
        
        # 计算内存使用量估算
        estimated_memory_gb = (clip_width * clip_height * 1) / (1024**3)  # uint8类型
        logger.info(f"要素 {feature_fid} 裁剪区域: {clip_width} x {clip_height}, 预估内存: {estimated_memory_gb:.2f} GB")
        
        # 如果预估内存超过限制，询问用户是否强制处理
        if estimated_memory_gb > max_memory_gb:
            logger.warning(f"要素 {feature_fid} 预估内存使用 {estimated_memory_gb:.2f} GB 超过限制 {max_memory_gb} GB")
            logger.info(f"将使用更小的分块大小强制处理要素 {feature_fid}")
            # 不跳过处理，继续使用更小的分块大小
        
        # 打开原始栅格数据集
        dataset = gdal.Open(raster_path)
        if dataset is None:
            logger.error(f"无法打开栅格文件: {raster_path}")
            return
        
        band = dataset.GetRasterBand(1)
        geotransform = raster_info['geotransform']
        
        # 创建裁剪区域的地理变换参数
        clip_geotransform = list(geotransform)
        clip_geotransform[0] = geotransform[0] + min_pixel_x * geotransform[1] + min_pixel_y * geotransform[2]
        clip_geotransform[3] = geotransform[3] + min_pixel_x * geotransform[4] + min_pixel_y * geotransform[5]
        
        # 创建输出文件路径
        output_filename = f"feature_{feature_fid}_clipped.tif"
        output_path = os.path.join(output_dir, output_filename)
        
        # 创建输出栅格文件
        driver = gdal.GetDriverByName('GTiff')
        output_dataset = driver.Create(
            output_path,
            clip_width,
            clip_height,
            1,
            gdal.GDT_Byte,
            options=['COMPRESS=LZW', 'TILED=YES']
        )
        
        if output_dataset is None:
            logger.error(f"无法创建输出文件: {output_path}")
            dataset = None
            return
        
        # 设置地理变换参数和投影信息
        output_dataset.SetGeoTransform(clip_geotransform)
        output_dataset.SetProjection(raster_info['projection'])
        output_band = output_dataset.GetRasterBand(1)
        nodata_value = raster_info.get('nodata', 0)
        output_band.SetNoDataValue(nodata_value)
        
        # 确定分块大小（基于内存限制和要素大小）
        if estimated_memory_gb > max_memory_gb:
            # 对于超大要素，使用更小的分块大小
            chunk_size = 1024 if estimated_memory_gb > 30 else 2048
            logger.info(f"要素 {feature_fid} 使用超大要素处理模式，分块大小: {chunk_size}")
        else:
            # 正常分块大小计算
            max_chunk_pixels = int((max_memory_gb * 1024**3) / 2)  # 除以2为掩膜和数据留出空间
            chunk_size = int(np.sqrt(max_chunk_pixels))
            chunk_size = min(chunk_size, 4096)  # 最大块大小限制
            chunk_size = max(chunk_size, 512)   # 最小块大小限制
        
        logger.info(f"要素 {feature_fid} 使用分块大小: {chunk_size} x {chunk_size}")
        
        # 分块处理
        for y_start in range(0, clip_height, chunk_size):
            y_end = min(y_start + chunk_size, clip_height)
            chunk_height = y_end - y_start
            
            for x_start in range(0, clip_width, chunk_size):
                x_end = min(x_start + chunk_size, clip_width)
                chunk_width = x_end - x_start
                
                # 读取当前块的栅格数据
                try:
                    chunk_data = band.ReadAsArray(
                        min_pixel_x + x_start, 
                        min_pixel_y + y_start, 
                        chunk_width, 
                        chunk_height
                    )
                    
                    if chunk_data is None:
                        logger.warning(f"要素 {feature_fid} 块 ({x_start},{y_start}) 读取失败")
                        continue
                    
                    # 创建当前块的地理变换参数
                    chunk_geotransform = list(clip_geotransform)
                    chunk_geotransform[0] = clip_geotransform[0] + x_start * clip_geotransform[1]
                    chunk_geotransform[3] = clip_geotransform[3] + y_start * clip_geotransform[5]
                    
                    # 创建当前块的要素掩膜
                    chunk_mask = rasterize_vector(
                        feature_geometry,
                        tuple(chunk_geotransform),
                        chunk_width,
                        chunk_height,
                        raster_info['projection']
                    )
                    
                    if chunk_mask is not None:
                        # 应用掩膜
                        chunk_data[chunk_mask == 0] = nodata_value
                    
                    # 写入当前块到输出文件
                    output_band.WriteArray(chunk_data, x_start, y_start)
                    
                except Exception as e:
                    logger.error(f"要素 {feature_fid} 处理块 ({x_start},{y_start}) 时出错: {str(e)}")
                    continue
        
        # 关闭数据集
        output_dataset = None
        dataset = None
        
        logger.info(f"成功保存要素 {feature_fid} 的裁剪栅格: {output_path}")
        
    except Exception as e:
        logger.error(f"保存要素 {feature_fid} 的裁剪栅格时出错: {str(e)}")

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
        bool: 是否成功裁剪并保存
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
            return False
        
        # 计算内存使用量估算
        estimated_memory_gb = (clip_width * clip_height * 1) / (1024**3)  # uint8类型
        logger.info(f"要素边界框尺寸: {clip_width} x {clip_height}, 预估内存: {estimated_memory_gb:.2f} GB")
        
        # 创建裁剪后tif文件的输出目录
        clipped_dir = os.path.join(OUTPUT_DIR, "clipped_rasters")
        os.makedirs(clipped_dir, exist_ok=True)
        
        # 保存裁剪后的tif文件
        if feature_fid is not None:
            save_clipped_raster(feature_geometry, raster_path, raster_info, 
                              min_pixel_x, min_pixel_y, max_pixel_x, max_pixel_y, 
                              feature_fid, clipped_dir)
            return True
        
        return False
        
    except Exception as e:
        logger.error(f"裁剪栅格时出错: {str(e)}")
        return False

def get_vector_features(vector_path, target_srs):
    """
    获取矢量文件中的所有要素，并转换投影
    
    Args:
        vector_path (str): 矢量文件路径
        target_srs (osr.SpatialReference): 目标空间参考系统
    
    Returns:
        list: 要素信息列表，每个元素包含 {'fid': fid, 'geometry_wkt': geometry_wkt, 'target_srs_wkt': target_srs_wkt}
    """
    logger.info(f"正在读取矢量文件: {vector_path}")
    
    # 打开矢量数据集
    vector_dataset = ogr.Open(vector_path)
    if vector_dataset is None:
        raise ValueError(f"无法打开矢量文件: {vector_path}")
    
    # 获取第一个图层
    layer = vector_dataset.GetLayer(0)
    if layer is None:
        raise ValueError(f"矢量文件中没有图层: {vector_path}")
    
    # 获取源空间参考系统
    source_srs = layer.GetSpatialRef()
    if source_srs is None:
        logger.warning(f"矢量文件没有投影信息，假设为WGS84: {vector_path}")
        source_srs = osr.SpatialReference()
        source_srs.ImportFromEPSG(4326)  # WGS84
    
    logger.info(f"矢量投影: {source_srs.GetAttrValue('PROJCS') or source_srs.GetAttrValue('GEOGCS')}")
    
    # 创建坐标转换
    coord_transform = None
    if not source_srs.IsSame(target_srs):
        logger.info("矢量投影与栅格投影不一致，将进行投影转换")
        coord_transform = osr.CoordinateTransformation(source_srs, target_srs)
    else:
        logger.info("矢量投影与栅格投影一致，无需转换")
    
    # 获取目标投影的WKT字符串
    target_srs_wkt = target_srs.ExportToWkt()
    
    # 读取所有要素
    features = []
    feature_count = layer.GetFeatureCount()
    logger.info(f"矢量文件包含 {feature_count} 个要素")
    
    for feature in layer:
        fid = feature.GetFID()
        geometry = feature.GetGeometryRef().Clone()
        
        # 检查几何体有效性
        if geometry is None or geometry.IsEmpty():
            logger.warning(f"要素 {fid} 的几何体为空，跳过处理")
            continue
        
        # 投影转换（如果需要）
        if coord_transform is not None:
            try:
                geometry.Transform(coord_transform)
            except Exception as e:
                logger.error(f"要素 {fid} 投影转换失败: {str(e)}")
                continue
        
        # 再次检查转换后的几何体有效性
        if geometry.IsEmpty():
            logger.warning(f"要素 {fid} 投影转换后几何体为空，跳过处理")
            continue
        
        # 将几何体转换为WKT字符串以便多进程传递
        geometry_wkt = geometry.ExportToWkt()
        
        features.append({
            'fid': fid,
            'geometry_wkt': geometry_wkt,
            'target_srs_wkt': target_srs_wkt
        })
    
    vector_dataset = None
    logger.info(f"成功读取 {len(features)} 个要素")
    
    return features

def clip_feature(feature_info):
    """
    裁剪单个要素的栅格数据
    
    Args:
        feature_info (dict): 要素信息，包含fid、geometry_wkt和target_srs_wkt
    
    Returns:
        bool: 是否成功处理
    """
    try:
        fid = feature_info['fid']
        geometry_wkt = feature_info['geometry_wkt']
        target_srs_wkt = feature_info['target_srs_wkt']
        
        logger.info(f"开始处理要素 {fid}")
        update_progress(feature_fid=fid)
        
        # 从WKT字符串重新构建几何体对象
        try:
            geometry = ogr.CreateGeometryFromWkt(geometry_wkt)
            if geometry is None:
                logger.error(f"要素 {fid}: 无法从WKT创建几何体")
                return False
            
            # 检查几何体有效性
            if geometry.IsEmpty():
                logger.warning(f"要素 {fid}: 几何体为空")
                return False
                
        except Exception as e:
            logger.error(f"要素 {fid}: 创建几何体失败: {str(e)}")
            return False
        
        # 获取栅格信息
        raster_info = get_raster_info(RASTER_PATH)
        
        # 裁剪栅格数据
        success = clip_raster_by_feature(
            geometry, 
            RASTER_PATH, 
            raster_info, 
            feature_fid=fid
        )
        
        if success:
            logger.info(f"要素 {fid} 处理完成")
        else:
            logger.warning(f"要素 {fid} 处理失败")
        
        update_progress(completed=True)
        return success
        
    except Exception as e:
        logger.error(f"处理要素时出错: {str(e)}")
        return False

def main():
    """
    主函数：裁剪栅格数据
    """
    logger.info("=" * 60)
    logger.info("开始裁剪栅格数据")
    logger.info("=" * 60)
    
    try:
        # 检查输入文件
        if not os.path.exists(VECTOR_PATH):
            raise FileNotFoundError(f"矢量文件不存在: {VECTOR_PATH}")
        if not os.path.exists(RASTER_PATH):
            raise FileNotFoundError(f"栅格文件不存在: {RASTER_PATH}")
        
        # 获取栅格投影信息
        raster_srs = get_raster_projection(RASTER_PATH)
        
        # 获取矢量要素
        features = get_vector_features(VECTOR_PATH, raster_srs)
        
        # 初始化进度跟踪
        GLOBAL_PROGRESS['total_features'] = len(features)
        GLOBAL_PROGRESS['start_time'] = time.time()
        
        logger.info(f"开始处理 {len(features)} 个要素")
        
        # 使用多进程处理
        num_processes = min(cpu_count(), len(features))
        logger.info(f"使用 {num_processes} 个进程进行并行处理")
        
        with Pool(processes=num_processes) as pool:
            results = pool.map(clip_feature, features)
        
        # 统计结果
        successful_count = sum(1 for result in results if result)
        failed_count = len(results) - successful_count
        
        logger.info("=" * 60)
        logger.info("裁剪栅格数据完成")
        logger.info(f"总要素数: {len(features)}")
        logger.info(f"成功处理: {successful_count}")
        logger.info(f"处理失败: {failed_count}")
        logger.info(f"输出目录: {os.path.join(OUTPUT_DIR, 'clipped_rasters')}")
        logger.info("=" * 60)
        
    except Exception as e:
        logger.error(f"程序执行出错: {str(e)}")
        sys.exit(1)

if __name__ == "__main__":
    main()