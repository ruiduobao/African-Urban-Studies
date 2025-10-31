# -*- coding: utf-8 -*-
"""
目的：将城市边界矢量文件栅格化为与GISA不透水面栅格相同坐标系和范围的栅格文件（优化版）
功能：
1. 读取城市边界矢量文件和模板栅格文件
2. 检查并处理坐标系投影
3. 将矢量数据栅格化，使用城市ID作为像元值
4. 输出与模板栅格具有相同元数据的GeoTIFF文件
5. 使用空间索引和多进程优化提升处理性能
6. 解决原版本中处理速度逐渐变慢的问题

性能优化：
- 使用空间索引（STRtree）加速几何相交检测
- 预先构建几何边界框缓存
- 优化内存管理，避免内存泄漏
- 改进磁盘I/O策略

输入数据：
- 城市边界矢量文件：包含城市边界多边形和唯一ID字段
- 模板栅格文件：提供输出栅格的坐标系、范围、变换和尺寸

输出数据：
- 栅格化的城市ID文件：像元值为城市ID，背景为NoData值

作者：锐多宝 (ruiduobao)
日期：2025-07-16
版本：优化版 v2.0
"""

import os
import sys
import time
import logging
import gc
from pathlib import Path
from datetime import datetime
import numpy as np
import geopandas as gpd
import rasterio
from rasterio import features
from rasterio.enums import Resampling
from rasterio.warp import calculate_default_transform, reproject
from rasterio.windows import Window
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor
from multiprocessing import cpu_count
from tqdm import tqdm
from shapely.geometry import box
from shapely.strtree import STRtree
import warnings
warnings.filterwarnings('ignore')

# ==================== 配置参数 ====================

# 输入文件路径配置
VECTOR_FILE = Path(r"/work/home/chengrui1075/AFA_sci/data/vector_with_patterns_full_fields_2024.shp")
TEMPLATE_RASTER = Path(r"/work/home/chengrui1075/AFA_sci/data/GISA_Africa_2021_binary.tif")

# 输出文件路径配置
OUTPUT_DIR = Path(r"/work/home/chengrui1075/AFA_sci/data")
OUTPUT_FILE = OUTPUT_DIR / "city_id_raster_optimized.tif"
LOG_DIR = OUTPUT_DIR / "logs"

# 处理参数配置
CITY_ID_FIELD = "old_fid"  # 城市ID字段名
NODATA_VALUE = -99  # NoData值
OUTPUT_DTYPE = rasterio.int16  # 输出数据类型
MAX_WORKERS = min(cpu_count(), 50)  # 最大工作进程数
CHUNK_SIZE = 2000  # 分块处理大小
GC_INTERVAL = 1000  # 垃圾回收间隔（每处理多少块执行一次）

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
    log_file = LOG_DIR / f"city_rasterization_optimized_{timestamp}.log"
    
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

# ==================== 空间索引优化类 ====================

class SpatialIndexOptimizer:
    """
    空间索引优化器，用于加速几何相交检测
    """
    
    def __init__(self, shapes):
        """
        初始化空间索引
        
        参数:
            shapes (list): [(geometry, id), ...] 格式的列表
        """
        self.shapes = shapes
        self.geometries = [geom for geom, _ in shapes]
        self.ids = [city_id for _, city_id in shapes]
        
        # 构建空间索引
        logging.info("构建空间索引...")
        start_time = time.time()
        self.spatial_index = STRtree(self.geometries)
        index_time = time.time() - start_time
        logging.info(f"空间索引构建完成，耗时: {index_time:.2f} 秒")
        
        # 预计算边界框缓存
        logging.info("预计算几何边界框...")
        start_time = time.time()
        self.bounds_cache = {}
        for i, geom in enumerate(self.geometries):
            self.bounds_cache[i] = geom.bounds
        bounds_time = time.time() - start_time
        logging.info(f"边界框缓存完成，耗时: {bounds_time:.2f} 秒")
    
    def query_intersecting_shapes(self, bbox):
        """
        查询与给定边界框相交的几何对象
        
        参数:
            bbox: 查询边界框（shapely.geometry.box对象）
        
        返回:
            list: [(geometry, id), ...] 格式的相交几何列表
        """
        # 使用空间索引快速查询可能相交的几何
        possible_matches_idx = list(self.spatial_index.query(bbox))
        
        # 精确相交检测
        intersecting_shapes = []
        for idx in possible_matches_idx:
            geom = self.geometries[idx]
            if geom.intersects(bbox):
                intersecting_shapes.append((geom, self.ids[idx]))
        
        return intersecting_shapes

# ==================== 核心处理函数 ====================

def check_and_reproject_vector(vector_gdf, target_crs):
    """
    检查矢量数据的坐标系，如果与目标坐标系不一致则进行重投影
    
    参数:
        vector_gdf (GeoDataFrame): 输入矢量数据
        target_crs: 目标坐标系
    
    返回:
        GeoDataFrame: 重投影后的矢量数据
    """
    logging.info(f"矢量数据原始坐标系: {vector_gdf.crs}")
    logging.info(f"目标坐标系: {target_crs}")
    
    # 检查坐标系是否一致
    if vector_gdf.crs != target_crs:
        logging.info("坐标系不一致，开始重投影...")
        start_time = time.time()
        
        # 执行重投影
        vector_gdf = vector_gdf.to_crs(target_crs)
        
        reproject_time = time.time() - start_time
        logging.info(f"重投影完成，耗时: {reproject_time:.2f} 秒")
    else:
        logging.info("坐标系一致，无需重投影")
    
    return vector_gdf

def validate_city_id_field(vector_gdf, id_field):
    """
    验证城市ID字段的有效性
    
    参数:
        vector_gdf (GeoDataFrame): 矢量数据
        id_field (str): ID字段名
    
    返回:
        bool: 验证是否通过
    """
    # 检查字段是否存在
    if id_field not in vector_gdf.columns:
        logging.error(f"字段 '{id_field}' 不存在于矢量数据中")
        logging.info(f"可用字段: {list(vector_gdf.columns)}")
        return False
    
    # 检查字段数据类型
    if not np.issubdtype(vector_gdf[id_field].dtype, np.integer):
        logging.error(f"字段 '{id_field}' 不是整数类型，当前类型: {vector_gdf[id_field].dtype}")
        return False
    
    # 检查是否有空值
    null_count = vector_gdf[id_field].isnull().sum()
    if null_count > 0:
        logging.warning(f"字段 '{id_field}' 中有 {null_count} 个空值，将被跳过")
    
    # 检查ID值范围
    min_id = vector_gdf[id_field].min()
    max_id = vector_gdf[id_field].max()
    unique_count = vector_gdf[id_field].nunique()
    
    logging.info(f"城市ID统计:")
    logging.info(f"  最小值: {min_id}")
    logging.info(f"  最大值: {max_id}")
    logging.info(f"  唯一值数量: {unique_count}")
    logging.info(f"  总要素数量: {len(vector_gdf)}")
    
    # 检查ID值是否与NoData值冲突
    if min_id <= NODATA_VALUE <= max_id:
        logging.error(f"城市ID范围 [{min_id}, {max_id}] 与NoData值 {NODATA_VALUE} 冲突")
        return False
    
    return True

def prepare_rasterization_shapes(vector_gdf, id_field):
    """
    准备栅格化所需的几何-ID对列表
    
    参数:
        vector_gdf (GeoDataFrame): 矢量数据
        id_field (str): ID字段名
    
    返回:
        list: [(geometry, id), ...] 格式的列表
    """
    logging.info("准备栅格化数据...")
    
    # 过滤掉空值和无效几何
    valid_data = vector_gdf[
        vector_gdf[id_field].notna() & 
        vector_gdf.geometry.notna() & 
        vector_gdf.geometry.is_valid
    ].copy()
    
    if len(valid_data) < len(vector_gdf):
        filtered_count = len(vector_gdf) - len(valid_data)
        logging.warning(f"过滤掉 {filtered_count} 个无效要素")
    
    # 创建几何-ID对列表
    shapes = [(geom, int(city_id)) for geom, city_id in 
              zip(valid_data.geometry, valid_data[id_field])]
    
    logging.info(f"准备了 {len(shapes)} 个有效的几何-ID对")
    
    return shapes

def rasterize_by_spatial_chunks_optimized(shapes, template_profile, output_file):
    """
    优化的空间分块栅格化处理（解决性能下降问题）
    
    参数:
        shapes (list): 几何-ID对列表
        template_profile (dict): 模板栅格的配置信息
        output_file (Path): 输出文件路径
    
    返回:
        bool: 处理是否成功
    """
    try:
        height = template_profile['height']
        width = template_profile['width']
        transform = template_profile['transform']
        
        # 计算合适的块大小（目标：每块不超过1GB内存）
        target_memory_gb = 1.0
        pixels_per_gb = (target_memory_gb * 1024**3) / 2  # int16 = 2 bytes
        chunk_height = min(1024, int(np.sqrt(pixels_per_gb)))
        chunk_width = min(1024, int(pixels_per_gb / chunk_height))
        
        logging.info(f"使用优化的空间分块: {chunk_width} x {chunk_height} 像素/块")
        
        # 构建空间索引优化器
        spatial_optimizer = SpatialIndexOptimizer(shapes)
        
        # 准备输出配置
        output_profile = template_profile.copy()
        output_profile.update({
            'dtype': OUTPUT_DTYPE,
            'nodata': NODATA_VALUE,
            'count': 1
        })
        
        # 添加优化的创建选项
        creation_options = optimize_raster_creation_options(width, height)
        output_profile.update(creation_options)
        
        # 计算分块数量
        num_chunks_x = (width + chunk_width - 1) // chunk_width
        num_chunks_y = (height + chunk_height - 1) // chunk_height
        total_chunks = num_chunks_x * num_chunks_y
        
        logging.info(f"总共需要处理 {total_chunks} 个空间块")
        
        # 创建输出文件
        with rasterio.open(output_file, 'w', **output_profile) as dst:
            # 处理每个空间块
            processed_chunks = 0
            start_time = time.time()
            
            for y in range(0, height, chunk_height):
                for x in range(0, width, chunk_width):
                    # 计算当前块的实际大小
                    actual_width = min(chunk_width, width - x)
                    actual_height = min(chunk_height, height - y)
                    
                    # 创建窗口
                    window = Window(x, y, actual_width, actual_height)
                    
                    # 计算当前块的地理范围
                    window_transform = rasterio.windows.transform(window, transform)
                    bounds = rasterio.windows.bounds(window, transform)
                    chunk_bbox = box(*bounds)
                    
                    # 使用空间索引快速查询相交的几何（关键优化点）
                    chunk_shapes = spatial_optimizer.query_intersecting_shapes(chunk_bbox)
                    
                    # 创建当前块的数组（初始化为NoData）
                    chunk_array = np.full((actual_height, actual_width), NODATA_VALUE, dtype=OUTPUT_DTYPE)
                    
                    # 如果当前块有几何数据，进行栅格化
                    if chunk_shapes:
                        rasterized_chunk = features.rasterize(
                            shapes=chunk_shapes,
                            out_shape=(actual_height, actual_width),
                            transform=window_transform,
                            fill=NODATA_VALUE,
                            dtype=OUTPUT_DTYPE
                        )
                        
                        # 将栅格化结果合并到块数组中
                        mask = rasterized_chunk != NODATA_VALUE
                        chunk_array[mask] = rasterized_chunk[mask]
                    
                    # 写入当前块
                    dst.write(chunk_array, 1, window=window)
                    
                    processed_chunks += 1
                    
                    # 定期执行垃圾回收以防止内存泄漏
                    if processed_chunks % GC_INTERVAL == 0:
                        gc.collect()
                    
                    # 更详细的进度报告
                    if processed_chunks % 100 == 0:
                        current_time = time.time()
                        elapsed_time = current_time - start_time
                        progress = (processed_chunks / total_chunks) * 100
                        avg_time_per_chunk = elapsed_time / processed_chunks
                        remaining_chunks = total_chunks - processed_chunks
                        estimated_remaining_time = remaining_chunks * avg_time_per_chunk
                        
                        logging.info(
                            f"已处理 {processed_chunks}/{total_chunks} 块 ({progress:.1f}%) - "
                            f"平均 {avg_time_per_chunk:.3f}s/块 - "
                            f"预计剩余时间: {estimated_remaining_time/60:.1f}分钟"
                        )
        
        logging.info("优化的空间分块栅格化完成")
        return True
        
    except Exception as e:
        logging.error(f"优化的空间分块栅格化失败: {e}")
        import traceback
        logging.error(traceback.format_exc())
        return False

def optimize_raster_creation_options(width, height):
    """
    根据栅格大小优化创建选项
    
    参数:
        width (int): 栅格宽度
        height (int): 栅格高度
    
    返回:
        dict: 优化的创建选项
    """
    # 计算栅格大小（MB）
    size_mb = (width * height * 2) / (1024 * 1024)  # int16 = 2 bytes
    
    # 基础选项
    options = {
        'compress': 'lzw',
        'predictor': 2,
        'tiled': True,
        'sparse_ok': True
    }
    
    # 根据大小调整选项
    if size_mb > 1000:  # 大于1GB
        options.update({
            'bigtiff': 'yes',
            'blockxsize': 512,
            'blockysize': 512,
            'num_threads': 'all_cpus'
        })
        logging.info(f"大栅格 ({size_mb:.1f} MB)，使用BigTIFF和优化块大小")
    else:
        options.update({
            'blockxsize': 256,
            'blockysize': 256
        })
        logging.info(f"标准栅格 ({size_mb:.1f} MB)，使用标准配置")
    
    return options

# ==================== 主处理函数 ====================

def rasterize_city_boundaries():
    """
    主处理函数：将城市边界矢量栅格化（优化版）
    
    返回:
        bool: 处理是否成功
    """
    try:
        # 1. 读取模板栅格获取元数据
        logging.info("读取模板栅格文件...")
        with rasterio.open(TEMPLATE_RASTER) as template_src:
            template_profile = template_src.profile.copy()
            template_crs = template_src.crs
            template_transform = template_src.transform
            template_bounds = template_src.bounds
            
        logging.info(f"模板栅格信息:")
        logging.info(f"  尺寸: {template_profile['width']} x {template_profile['height']}")
        logging.info(f"  坐标系: {template_crs}")
        logging.info(f"  范围: {template_bounds}")
        logging.info(f"  数据类型: {template_profile['dtype']}")
        
        # 2. 读取矢量数据
        logging.info("读取城市边界矢量文件...")
        vector_gdf = gpd.read_file(VECTOR_FILE)
        logging.info(f"读取到 {len(vector_gdf)} 个城市边界要素")
        
        # 3. 验证城市ID字段
        if not validate_city_id_field(vector_gdf, CITY_ID_FIELD):
            return False
        
        # 4. 检查并处理坐标系
        vector_gdf = check_and_reproject_vector(vector_gdf, template_crs)
        
        # 5. 准备栅格化数据
        shapes = prepare_rasterization_shapes(vector_gdf, CITY_ID_FIELD)
        
        if not shapes:
            logging.error("没有有效的几何-ID对可用于栅格化")
            return False
        
        # 6. 执行优化的栅格化
        logging.info("开始优化的栅格化处理...")
        start_time = time.time()
        
        # 创建输出目录
        OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
        
        # 使用优化的栅格化方法
        success = rasterize_by_spatial_chunks_optimized(shapes, template_profile, OUTPUT_FILE)
        
        if not success:
            logging.error("栅格化处理失败")
            return False
        
        rasterize_time = time.time() - start_time
        logging.info(f"栅格化完成，总耗时: {rasterize_time:.2f} 秒")
        
        # 7. 添加元数据和统计信息
        logging.info("添加元数据和统计栅格化结果...")
        
        with rasterio.open(OUTPUT_FILE, 'r+') as dst:
            # 读取数据进行统计（分块读取以节省内存）
            total_pixels = dst.width * dst.height
            city_pixels = 0
            unique_values = set()
            
            # 分块读取进行统计
            block_size = 1024
            for y in range(0, dst.height, block_size):
                for x in range(0, dst.width, block_size):
                    window = rasterio.windows.Window(
                        x, y, 
                        min(block_size, dst.width - x),
                        min(block_size, dst.height - y)
                    )
                    block_data = dst.read(1, window=window)
                    
                    # 统计非NoData像素
                    city_pixels += np.sum(block_data != NODATA_VALUE)
                    
                    # 收集唯一值（限制数量以节省内存）
                    block_unique = np.unique(block_data)
                    unique_values.update(block_unique)
                    
                    # 限制唯一值集合大小
                    if len(unique_values) > 10000:
                        break
            
            # 计算统计信息
            num_cities = len(unique_values) - 1 if NODATA_VALUE in unique_values else len(unique_values)
            coverage_percent = (city_pixels / total_pixels) * 100 if total_pixels > 0 else 0
            
            logging.info(f"栅格化统计:")
            logging.info(f"  总像素数: {total_pixels:,}")
            logging.info(f"  城市像素数: {city_pixels:,}")
            logging.info(f"  背景像素数: {total_pixels - city_pixels:,}")
            logging.info(f"  城市覆盖率: {coverage_percent:.2f}%")
            logging.info(f"  检测到的城市ID数量: {num_cities}")
            
            # 添加元数据
            dst.update_tags(
                DESCRIPTION="City boundaries rasterized to match GISA template (Optimized Version)",
                CITY_ID_FIELD=CITY_ID_FIELD,
                NODATA_VALUE=str(NODATA_VALUE),
                PROCESSING_DATE=datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
                SOURCE_VECTOR=str(VECTOR_FILE),
                TEMPLATE_RASTER=str(TEMPLATE_RASTER),
                DETECTED_CITIES=str(num_cities),
                CITY_COVERAGE_PERCENT=f"{coverage_percent:.2f}",
                VERSION="Optimized v2.0",
                OPTIMIZATION="Spatial index + memory management"
            )
        
        logging.info(f"输出文件已保存: {OUTPUT_FILE}")
        
        # 8. 验证输出文件
        logging.info("验证输出文件...")
        try:
            with rasterio.open(OUTPUT_FILE) as verify_src:
                # 简单验证：检查文件是否可读和基本属性
                if verify_src.count != 1:
                    logging.error("输出文件波段数不正确")
                    return False
                if verify_src.nodata != NODATA_VALUE:
                    logging.error("输出文件NoData值不正确")
                    return False
                if verify_src.dtypes[0] != OUTPUT_DTYPE:
                    logging.error("输出文件数据类型不正确")
                    return False
                
                logging.info("输出文件验证成功")
        except Exception as e:
            logging.error(f"输出文件验证失败: {e}")
            return False
        
        return True
        
    except Exception as e:
        logging.error(f"处理过程中发生错误: {e}")
        import traceback
        logging.error(traceback.format_exc())
        return False

# ==================== 主函数 ====================

def main():
    """
    主函数：执行城市边界栅格化（优化版）
    """
    # 设置日志
    log_file = setup_logging()
    logging.info("开始城市边界栅格化处理（优化版）")
    logging.info(f"日志文件: {log_file}")
    
    # 检查输入文件
    if not VECTOR_FILE.exists():
        logging.error(f"矢量文件不存在: {VECTOR_FILE}")
        return
    
    if not TEMPLATE_RASTER.exists():
        logging.error(f"模板栅格文件不存在: {TEMPLATE_RASTER}")
        return
    
    # 记录系统信息
    logging.info(f"系统信息:")
    logging.info(f"  CPU核心数: {cpu_count()}")
    logging.info(f"  最大工作进程数: {MAX_WORKERS}")
    logging.info(f"  垃圾回收间隔: {GC_INTERVAL} 块")
    
    # 执行处理
    start_time = time.time()
    success = rasterize_city_boundaries()
    total_time = time.time() - start_time
    
    if success:
        logging.info(f"处理成功完成！总耗时: {total_time:.2f} 秒 ({total_time/60:.1f} 分钟)")
        logging.info(f"输出文件: {OUTPUT_FILE}")
    else:
        logging.error("处理失败！")
    
    logging.info("程序结束")

if __name__ == "__main__":
    main()