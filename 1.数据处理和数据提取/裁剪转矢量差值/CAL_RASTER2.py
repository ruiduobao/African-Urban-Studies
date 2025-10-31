# -*- coding: utf-8 -*-
"""
目的：将城市边界矢量文件栅格化为与GISA不透水面栅格相同坐标系和范围的栅格文件
功能：
1. 读取城市边界矢量文件和模板栅格文件
2. 检查并处理坐标系投影
3. 将矢量数据栅格化，使用城市ID作为像元值
4. 输出与模板栅格具有相同元数据的GeoTIFF文件
5. 使用空间分块并行处理，充分利用多核CPU
6. 使用进度条显示处理进度

输入数据：
- 城市边界矢量文件：包含城市边界多边形和唯一ID字段
- 模板栅格文件：提供输出栅格的坐标系、范围、变换和尺寸

输出数据：
- 栅格化的城市ID文件：像元值为城市ID，背景为NoData值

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
import geopandas as gpd
import rasterio
from rasterio import features
from rasterio.windows import Window
from rasterio.enums import Resampling
from rasterio.warp import calculate_default_transform, reproject
from multiprocessing import Pool, cpu_count, Manager
from shapely.geometry import box
from tqdm import tqdm
import warnings
warnings.filterwarnings('ignore')

# ==================== 配置参数 ====================

# 输入文件路径配置
VECTOR_FILE = Path(r"/work/home/chengrui1075/AFA_sci/data/vector_with_patterns_full_fields_2024.shp")
TEMPLATE_RASTER = Path(r"/work/home/chengrui1075/AFA_sci/data/GISA_Africa_2021_binary.tif")

# 输出文件路径配置
OUTPUT_DIR = Path(r"/work/home/chengrui1075/AFA_sci/data")
OUTPUT_FILE = OUTPUT_DIR / "city_id_raster.tif"
LOG_DIR = OUTPUT_DIR / "logs"

# 处理参数配置
CITY_ID_FIELD = "old_fid"  # 城市ID字段名
NODATA_VALUE = -99  # NoData值
OUTPUT_DTYPE = rasterio.int16  # 输出数据类型
MAX_WORKERS = min(cpu_count(), 54)  # 最大工作进程数，设置为可用CPU核心数
CHUNK_SIZE = 2048  # 分块大小（像素）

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
    log_file = LOG_DIR / f"city_rasterization_{timestamp}.log"
    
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

def calculate_optimal_chunk_size(width, height, num_workers):
    """
    计算最佳分块大小
    
    参数:
        width (int): 栅格宽度
        height (int): 栅格高度
        num_workers (int): 工作进程数
    
    返回:
        tuple: (chunk_width, chunk_height)
    """
    # 计算总像素数
    total_pixels = width * height
    
    # 估计每个进程处理的像素数
    pixels_per_worker = total_pixels / num_workers
    
    # 计算每个块的大小（尽量接近正方形）
    chunk_size = int(np.sqrt(pixels_per_worker))
    
    # 确保块大小至少为512，最大为4096
    chunk_size = max(512, min(4096, chunk_size))
    
    # 如果数据很大，增加块大小以减少总块数
    if total_pixels > 1e9:  # 超过10亿像素
        chunk_size = max(chunk_size, 2048)
    
    return chunk_size, chunk_size

def generate_chunks(width, height, chunk_size):
    """
    生成空间分块的窗口列表
    
    参数:
        width (int): 栅格宽度
        height (int): 栅格高度
        chunk_size (int): 分块大小
    
    返回:
        list: [(window, transform), ...] 格式的列表
    """
    chunks = []
    
    # 计算x和y方向的块数
    num_x_chunks = (width + chunk_size - 1) // chunk_size
    num_y_chunks = (height + chunk_size - 1) // chunk_size
    
    # 生成所有块
    for y in range(0, num_y_chunks):
        for x in range(0, num_x_chunks):
            # 计算当前块的实际大小
            x_offset = x * chunk_size
            y_offset = y * chunk_size
            x_size = min(chunk_size, width - x_offset)
            y_size = min(chunk_size, height - y_offset)
            
            # 创建窗口
            window = Window(x_offset, y_offset, x_size, y_size)
            
            # 添加到列表
            chunks.append((window, x, y))
    
    return chunks

def process_chunk(args):
    """
    处理单个空间块的栅格化
    
    参数:
        args: 包含以下元素的元组
            window (Window): 窗口对象
            x (int): 块的x索引
            y (int): 块的y索引
            shapes (list): 几何-ID对列表
            transform (Affine): 栅格变换
            nodata (int): NoData值
    
    返回:
        tuple: (窗口, 栅格化数据, x索引, y索引)
    """
    window, x, y, shapes, transform, nodata = args
    
    try:
        # 计算当前块的地理范围
        window_transform = rasterio.windows.transform(window, transform)
        bounds = rasterio.windows.bounds(window, transform)
        chunk_bbox = box(*bounds)
        
        # 筛选与当前块相交的几何
        chunk_shapes = []
        for geom, city_id in shapes:
            if geom.intersects(chunk_bbox):
                chunk_shapes.append((geom, city_id))
        
        # 如果当前块没有几何数据，返回全NoData的数组
        if not chunk_shapes:
            chunk_array = np.full((window.height, window.width), nodata, dtype=OUTPUT_DTYPE)
            return window, chunk_array, x, y
        
        # 执行栅格化
        chunk_array = features.rasterize(
            shapes=chunk_shapes,
            out_shape=(window.height, window.width),
            transform=window_transform,
            fill=nodata,
            dtype=OUTPUT_DTYPE,
            all_touched=False
        )
        
        return window, chunk_array, x, y
        
    except Exception as e:
        # 记录错误但不中断进程
        print(f"块处理错误 ({x}, {y}): {e}")
        # 返回空数据
        chunk_array = np.full((window.height, window.width), nodata, dtype=OUTPUT_DTYPE)
        return window, chunk_array, x, y

def rasterize_parallel(shapes, template_profile, output_file, num_workers):
    """
    使用多进程并行栅格化处理
    
    参数:
        shapes (list): 几何-ID对列表
        template_profile (dict): 模板栅格的配置信息
        output_file (Path): 输出文件路径
        num_workers (int): 工作进程数
    
    返回:
        bool: 处理是否成功
    """
    try:
        height = template_profile['height']
        width = template_profile['width']
        transform = template_profile['transform']
        
        # 计算内存需求
        memory_gb = (height * width * 2) / (1024**3)  # int16 = 2 bytes
        logging.info(f"栅格尺寸: {width} x {height}")
        logging.info(f"预计内存需求: {memory_gb:.1f} GB")
        
        # 计算最佳分块大小
        chunk_size = calculate_optimal_chunk_size(width, height, num_workers)
        logging.info(f"使用分块大小: {chunk_size}x{chunk_size} 像素")
        
        # 生成分块
        chunks = generate_chunks(width, height, chunk_size)
        total_chunks = len(chunks)
        logging.info(f"总共生成 {total_chunks} 个空间块")
        
        # 准备输出配置
        output_profile = template_profile.copy()
        output_profile.update({
            'dtype': OUTPUT_DTYPE,
            'nodata': NODATA_VALUE,
            'count': 1,
            'compress': 'lzw',
            'predictor': 2,
            'tiled': True,
            'blockxsize': 256,
            'blockysize': 256
        })
        
        # 如果栅格很大，使用BigTIFF格式
        if memory_gb > 4:
            output_profile.update({
                'bigtiff': 'yes',
                'blockxsize': 512,
                'blockysize': 512
            })
        
        # 创建输出文件
        with rasterio.open(output_file, 'w', **output_profile) as dst:
            # 准备进程池
            logging.info(f"启动 {num_workers} 个工作进程")
            
            # 创建共享的进度计数器
            manager = Manager()
            counter = manager.Value('i', 0)
            
            # 创建进度条
            with tqdm(total=total_chunks, desc="栅格化进度") as pbar:
                # 定义回调函数来更新进度条
                def update_progress(result):
                    window, chunk_array, x, y = result
                    # 写入数据
                    dst.write(chunk_array, 1, window=window)
                    # 更新进度
                    with counter.get_lock():
                        counter.value += 1
                        pbar.update(1)
                
                # 创建进程池
                with Pool(processes=num_workers) as pool:
                    # 准备任务参数
                    tasks = [(chunk[0], chunk[1], chunk[2], shapes, transform, NODATA_VALUE) for chunk in chunks]
                    
                    # 提交所有任务
                    results = []
                    for task in tasks:
                        result = pool.apply_async(process_chunk, (task,), callback=update_progress)
                        results.append(result)
                    
                    # 等待所有任务完成
                    for result in results:
                        result.wait()
        
        logging.info("并行栅格化处理完成")
        return True
        
    except Exception as e:
        logging.error(f"并行栅格化失败: {e}")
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
    主处理函数：将城市边界矢量栅格化
    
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
        
        # 6. 执行栅格化
        logging.info("开始栅格化处理...")
        start_time = time.time()
        
        # 创建输出目录
        OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
        
        # 使用并行栅格化方法
        success = rasterize_parallel(shapes, template_profile, OUTPUT_FILE, MAX_WORKERS)
        
        if not success:
            logging.error("栅格化处理失败")
            return False
        
        rasterize_time = time.time() - start_time
        logging.info(f"栅格化完成，耗时: {rasterize_time:.2f} 秒")
        
        # 7. 添加元数据和统计信息
        logging.info("添加元数据和统计栅格化结果...")
        
        with rasterio.open(OUTPUT_FILE, 'r+') as dst:
            # 读取数据进行统计
            print("正在统计栅格化结果...")
            # 创建进度条
            with tqdm(total=100, desc="统计进度", bar_format='{l_bar}{bar}| {n_fmt}/{total_fmt} [{elapsed}<{remaining}]') as pbar:
                # 更新进度到10%表示开始处理
                pbar.update(10)
                
                # 读取整个栅格数据
                data = dst.read(1)
                
                # 更新进度到50%
                pbar.update(40)
                
                # 计算统计信息
                total_pixels = dst.width * dst.height
                city_pixels = np.sum(data != NODATA_VALUE)
                unique_values = np.unique(data)
                
                # 更新进度到90%
                pbar.update(40)
                
                # 计算统计信息
                num_cities = len(unique_values) - 1 if NODATA_VALUE in unique_values else len(unique_values)
                coverage_percent = (city_pixels / total_pixels) * 100 if total_pixels > 0 else 0
                
                # 更新进度到100%
                pbar.update(10)
            
            logging.info(f"栅格化统计:")
            logging.info(f"  总像素数: {total_pixels:,}")
            logging.info(f"  城市像素数: {city_pixels:,}")
            logging.info(f"  背景像素数: {total_pixels - city_pixels:,}")
            logging.info(f"  城市覆盖率: {coverage_percent:.2f}%")
            logging.info(f"  检测到的城市ID数量: {num_cities}")
            
            # 添加元数据
            dst.update_tags(
                DESCRIPTION="City boundaries rasterized to match GISA template",
                CITY_ID_FIELD=CITY_ID_FIELD,
                NODATA_VALUE=str(NODATA_VALUE),
                PROCESSING_DATE=datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
                SOURCE_VECTOR=str(VECTOR_FILE),
                TEMPLATE_RASTER=str(TEMPLATE_RASTER),
                DETECTED_CITIES=str(num_cities),
                CITY_COVERAGE_PERCENT=f"{coverage_percent:.2f}"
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
    主函数：执行城市边界栅格化
    """
    # 设置日志
    log_file = setup_logging()
    logging.info("开始城市边界栅格化处理")
    logging.info(f"日志文件: {log_file}")
    
    # 检查输入文件
    if not VECTOR_FILE.exists():
        logging.error(f"矢量文件不存在: {VECTOR_FILE}")
        return
    
    if not TEMPLATE_RASTER.exists():
        logging.error(f"模板栅格文件不存在: {TEMPLATE_RASTER}")
        return
    
    # 显示处理配置
    logging.info(f"处理配置:")
    logging.info(f"  矢量文件: {VECTOR_FILE}")
    logging.info(f"  模板栅格: {TEMPLATE_RASTER}")
    logging.info(f"  输出文件: {OUTPUT_FILE}")
    logging.info(f"  城市ID字段: {CITY_ID_FIELD}")
    logging.info(f"  NoData值: {NODATA_VALUE}")
    logging.info(f"  输出数据类型: {OUTPUT_DTYPE}")
    logging.info(f"  最大工作进程数: {MAX_WORKERS}")
    logging.info(f"  分块大小: {CHUNK_SIZE}")
    
    # 开始处理
    start_time = time.time()
    
    success = rasterize_city_boundaries()
    
    # 处理完成统计
    end_time = time.time()
    total_time = end_time - start_time
    
    logging.info("\n=== 处理总结 ===")
    logging.info(f"总处理时间: {total_time:.2f} 秒 ({total_time/60:.2f} 分钟)")
    
    if success:
        logging.info("城市边界栅格化处理完成！")
        logging.info(f"输出文件: {OUTPUT_FILE}")
    else:
        logging.error("城市边界栅格化处理失败，请检查错误信息")
    
    logging.info("程序结束")

if __name__ == "__main__":
    main() 