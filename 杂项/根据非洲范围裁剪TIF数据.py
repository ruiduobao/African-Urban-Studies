# -*- coding: utf-8 -*-
"""
目的：根据非洲范围矢量边界裁剪GISA逐年TIF数据
功能：
1. 读取非洲范围矢量边界文件
2. 批量处理逐年GISA TIF文件
3. 使用矢量边界进行栅格裁剪
4. 采用分块处理防止内存溢出
5. 保持原有的LZW压缩、tile512等设置
6. 自动转换矢量坐标系到栅格坐标系

输入数据：
- TIF文件目录：F:\BaiduSyncdisk\论文\非洲城市发展和驱动力分析\数据\GISA_不透水面\逐年GISA
- 矢量边界：F:\BaiduSyncdisk\论文\非洲城市发展和驱动力分析\数据\非洲范围数据\非洲范围数据_国家合并.shp
- 输出目录：F:\BaiduSyncdisk\论文\非洲城市发展和驱动力分析\数据\GISA_不透水面\逐年GISA_裁剪非洲

性能优化：
- 分块处理（16块）防止内存溢出
- 多进程并行处理多个文件
- 预先计算裁剪边界
- 保持原有压缩和分块设置
"""

import os
import sys
import time
import logging
from datetime import datetime
import numpy as np
import rasterio
from rasterio.mask import mask
from rasterio.warp import transform_bounds, reproject, Resampling
from rasterio.windows import Window
from rasterio.features import geometry_mask
import geopandas as gpd
from shapely.geometry import box
from concurrent.futures import ProcessPoolExecutor, as_completed
from multiprocessing import cpu_count
import glob
import psutil  # 用于内存监控
import warnings
warnings.filterwarnings('ignore')

# 配置路径
INPUT_DIR = r"F:\BaiduSyncdisk\论文\非洲城市发展和驱动力分析\数据\GISA_不透水面\逐年GISA"
VECTOR_FILE = r"F:\BaiduSyncdisk\论文\非洲城市发展和驱动力分析\数据\非洲范围数据\非洲范围数据_国家合并.shp"
OUTPUT_DIR = r"F:\BaiduSyncdisk\论文\非洲城市发展和驱动力分析\数据\GISA_不透水面\逐年GISA_裁剪非洲"
LOG_DIR = os.path.join(OUTPUT_DIR, "logs")

# 分块参数
NUM_CHUNKS = 16  # 分为16块处理

def setup_logging():
    """设置日志记录"""
    # 创建日志目录
    os.makedirs(LOG_DIR, exist_ok=True)
    
    # 设置日志文件名（包含时间戳）
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    log_file = os.path.join(LOG_DIR, f"clip_africa_tif_{timestamp}.log")
    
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

def load_africa_boundary(vector_file, target_crs):
    """
    加载非洲边界矢量并转换到目标坐标系
    
    参数:
        vector_file: 矢量文件路径
        target_crs: 目标坐标系
    
    返回:
        geopandas.GeoDataFrame: 转换后的矢量数据
    """
    try:
        # 读取矢量文件
        logging.info(f"读取矢量边界文件: {vector_file}")
        gdf = gpd.read_file(vector_file)
        logging.info(f"矢量原始坐标系: {gdf.crs}")
        logging.info(f"矢量要素数量: {len(gdf)}")
        
        # 转换坐标系到目标坐标系
        if gdf.crs != target_crs:
            logging.info(f"转换矢量坐标系从 {gdf.crs} 到 {target_crs}")
            gdf = gdf.to_crs(target_crs)
        
        # 合并所有几何体为单一多边形（如果有多个要素）
        if len(gdf) > 1:
            logging.info("合并多个矢量要素为单一边界")
            geometry = gdf.geometry.unary_union
            gdf = gpd.GeoDataFrame([1], geometry=[geometry], crs=target_crs)
        
        return gdf
        
    except Exception as e:
        logging.error(f"加载矢量边界失败: {e}")
        raise

def check_memory_usage():
    """
    检查当前内存使用情况
    
    返回:
        dict: 内存使用信息
    """
    memory = psutil.virtual_memory()
    return {
        'total_gb': memory.total / (1024**3),
        'available_gb': memory.available / (1024**3),
        'used_gb': memory.used / (1024**3),
        'percent': memory.percent
    }

def estimate_memory_requirement(width, height, dtype):
    """
    估算处理所需内存
    
    参数:
        width: 栅格宽度
        height: 栅格高度
        dtype: 数据类型
    
    返回:
        float: 估算内存需求（GB）
    """
    if dtype == 'uint8':
        bytes_per_pixel = 1
    elif dtype == 'uint16':
        bytes_per_pixel = 2
    elif dtype == 'int32' or dtype == 'float32':
        bytes_per_pixel = 4
    else:
        bytes_per_pixel = 8
    
    # 估算需要3倍内存（原始数据 + 掩膜 + 输出）
    total_bytes = width * height * bytes_per_pixel * 3
    return total_bytes / (1024**3)

def clip_single_tif_chunked(args):
    """
    使用真正分块方式裁剪单个TIF文件（内存优化版）
    
    参数:
        args: (input_file, output_file, africa_gdf)
    
    返回:
        dict: 处理结果
    """
    input_file, output_file, africa_gdf = args
    
    try:
        logging.info(f"开始处理文件: {os.path.basename(input_file)}")
        
        # 打开输入文件
        with rasterio.open(input_file) as src:
            # 获取栅格信息
            src_profile = src.profile
            src_bounds = src.bounds
            src_transform = src.transform
            height, width = src.height, src.width
            
            logging.info(f"  - 栅格尺寸: {width} x {height}")
            logging.info(f"  - 坐标系: {src.crs}")
            logging.info(f"  - 数据类型: {src.dtypes[0]}")
            
            # 确保矢量坐标系与栅格一致
            if africa_gdf.crs != src.crs:
                africa_gdf = africa_gdf.to_crs(src.crs)
            
            # 获取矢量几何体
            africa_geom = africa_gdf.geometry.values
            
            # 计算矢量边界框
            vector_bounds = africa_gdf.total_bounds
            
            # 计算与栅格的交集边界
            clip_left = max(vector_bounds[0], src_bounds.left)
            clip_bottom = max(vector_bounds[1], src_bounds.bottom)
            clip_right = min(vector_bounds[2], src_bounds.right)
            clip_top = min(vector_bounds[3], src_bounds.top)
            
            # 转换为像素坐标
            from rasterio.windows import from_bounds
            clip_window = from_bounds(clip_left, clip_bottom, clip_right, clip_top, src_transform)
            
            # 确保窗口在有效范围内
            clip_window = clip_window.intersection(Window(0, 0, width, height))
            
            if clip_window.width <= 0 or clip_window.height <= 0:
                logging.warning(f"矢量边界与栅格无交集，跳过文件: {os.path.basename(input_file)}")
                return {
                    'success': False,
                    'input_file': input_file,
                    'output_file': output_file,
                    'error': '矢量边界与栅格无交集'
                }
            
            # 计算分块大小（基于可用内存动态调整）
            memory_info = check_memory_usage()
            # 目标每块使用不超过1GB内存
            target_memory_per_chunk = 1.0  # GB
            bytes_per_pixel = 1 if src.dtypes[0] == 'uint8' else 2
            pixels_per_chunk = int(target_memory_per_chunk * 1024**3 / bytes_per_pixel)
            chunk_size = int(np.sqrt(pixels_per_chunk))
            chunk_size = min(chunk_size, 8192)  # 最大8192像素
            chunk_size = max(chunk_size, 1024)  # 最小1024像素
            
            logging.info(f"  - 可用内存: {memory_info['available_gb']:.1f} GB")
            logging.info(f"  - 分块大小: {chunk_size} x {chunk_size}")
            
            # 计算需要的分块数量
            clip_height = int(clip_window.height)
            clip_width = int(clip_window.width)
            
            rows = int(np.ceil(clip_height / chunk_size))
            cols = int(np.ceil(clip_width / chunk_size))
            total_chunks = rows * cols
            
            logging.info(f"  - 裁剪区域尺寸: {clip_width} x {clip_height}")
            logging.info(f"  - 分块数量: {rows} x {cols} = {total_chunks}")
            
            # 创建输出文件配置
            clipped_transform = src.window_transform(clip_window)
            output_profile = src_profile.copy()
            output_profile.update({
                'height': clip_height,
                'width': clip_width,
                'transform': clipped_transform,
                'compress': 'lzw',
                'tiled': True,
                'blockxsize': 512,
                'blockysize': 512,
                'BIGTIFF': 'YES'
            })
            
            # 创建输出文件
            with rasterio.open(output_file, 'w', **output_profile) as dst:
                valid_pixels = 0
                processed_chunks = 0
                
                # 分块处理
                for row in range(rows):
                    for col in range(cols):
                        # 计算当前块的窗口
                        start_row = row * chunk_size
                        start_col = col * chunk_size
                        end_row = min(start_row + chunk_size, clip_height)
                        end_col = min(start_col + chunk_size, clip_width)
                        
                        # 创建相对于裁剪窗口的子窗口
                        chunk_window = Window(
                            col_off=clip_window.col_off + start_col,
                            row_off=clip_window.row_off + start_row,
                            width=end_col - start_col,
                            height=end_row - start_row
                        )
                        
                        try:
                            # 读取当前块的数据
                            chunk_data = src.read(1, window=chunk_window)
                            chunk_transform = src.window_transform(chunk_window)
                            
                            # 生成当前块的掩膜
                            mask_array = ~geometry_mask(
                                africa_geom,
                                transform=chunk_transform,
                                invert=False,
                                out_shape=chunk_data.shape
                            )
                            
                            # 应用掩膜
                            masked_data = np.where(mask_array, chunk_data, 0).astype(src.dtypes[0])
                            
                            # 写入输出文件的对应位置
                            dst.write(
                                masked_data,
                                1,
                                window=Window(
                                    col_off=start_col,
                                    row_off=start_row,
                                    width=end_col - start_col,
                                    height=end_row - start_row
                                )
                            )
                            
                            # 统计有效像素
                            valid_pixels += np.sum(masked_data > 0)
                            processed_chunks += 1
                            
                            # 定期报告进度
                            if processed_chunks % max(1, total_chunks // 10) == 0:
                                progress = processed_chunks / total_chunks * 100
                                logging.info(f"  - 处理进度: {progress:.1f}% ({processed_chunks}/{total_chunks})")
                                
                        except Exception as chunk_error:
                            logging.warning(f"  - 块 ({row},{col}) 处理失败: {chunk_error}")
                            continue
                
                # 添加元数据
                dst.update_tags(
                    SOURCE_FILE=os.path.basename(input_file),
                    CLIP_BOUNDARY="Africa boundary",
                    PROCESSING_DATE=datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
                    DESCRIPTION="Clipped to Africa boundary using true chunked processing",
                    CHUNK_SIZE=str(chunk_size),
                    TOTAL_CHUNKS=str(total_chunks)
                )
            
            # 计算最终统计信息
            total_pixels = clip_height * clip_width
            
            return {
                'success': True,
                'input_file': input_file,
                'output_file': output_file,
                'original_size': (width, height),
                'clipped_size': (clip_width, clip_height),
                'valid_pixels': int(valid_pixels),
                'total_pixels': int(total_pixels),
                'chunks_processed': processed_chunks,
                'total_chunks': total_chunks,
                'compression_ratio': os.path.getsize(output_file) / os.path.getsize(input_file) if os.path.exists(output_file) else 0
            }
            
    except Exception as e:
        return {
            'success': False,
            'input_file': input_file,
            'output_file': output_file,
            'error': str(e)
        }

def main():
    """
    主函数：执行TIF文件裁剪处理
    """
    # 设置日志
    log_file = setup_logging()
    logging.info("开始根据非洲范围裁剪TIF数据")
    logging.info(f"日志文件: {log_file}")
    
    # 检查输入目录
    if not os.path.exists(INPUT_DIR):
        logging.error(f"输入目录不存在: {INPUT_DIR}")
        return
    
    # 检查矢量文件
    if not os.path.exists(VECTOR_FILE):
        logging.error(f"矢量文件不存在: {VECTOR_FILE}")
        return
    
    # 创建输出目录
    os.makedirs(OUTPUT_DIR, exist_ok=True)
    logging.info(f"输出目录: {OUTPUT_DIR}")
    
    # 查找所有TIF文件
    tif_pattern = os.path.join(INPUT_DIR, "*.tif")
    tif_files = glob.glob(tif_pattern)
    
    if not tif_files:
        logging.error(f"在输入目录中未找到TIF文件: {INPUT_DIR}")
        return
    
    logging.info(f"找到 {len(tif_files)} 个TIF文件待处理")
    
    # 读取第一个文件获取坐标系信息
    try:
        with rasterio.open(tif_files[0]) as src:
            target_crs = src.crs
            logging.info(f"目标坐标系: {target_crs}")
    except Exception as e:
        logging.error(f"读取第一个TIF文件失败: {e}")
        return
    
    # 加载非洲边界矢量
    try:
        africa_gdf = load_africa_boundary(VECTOR_FILE, target_crs)
        logging.info("非洲边界矢量加载成功")
    except Exception as e:
        logging.error(f"加载非洲边界矢量失败: {e}")
        return
    
    # 准备处理参数
    process_args = []
    for tif_file in tif_files:
        filename = os.path.basename(tif_file)
        output_file = os.path.join(OUTPUT_DIR, filename)
        process_args.append((tif_file, output_file, africa_gdf))
    
    # 开始处理
    start_time = time.time()
    successful_files = 0
    failed_files = 0
    
    # 使用多进程处理（保守设置以避免内存问题）
    memory_info = check_memory_usage()
    # 根据可用内存动态调整进程数
    if memory_info['available_gb'] > 32:
        max_workers = min(cpu_count(), 4)
    elif memory_info['available_gb'] > 16:
        max_workers = min(cpu_count(), 2)
    else:
        max_workers = 1
    
    logging.info(f"当前系统内存: {memory_info['available_gb']:.1f} GB")
    logging.info(f"使用多进程处理，进程数: {max_workers}")
    
    try:
        with ProcessPoolExecutor(max_workers=max_workers) as executor:
            # 提交所有任务
            future_to_file = {executor.submit(clip_single_tif_chunked, args): args[0] for args in process_args}
            
            # 处理结果
            for future in as_completed(future_to_file):
                input_file = future_to_file[future]
                try:
                    result = future.result()
                    
                    if result['success']:
                        successful_files += 1
                        logging.info(f"✓ {os.path.basename(result['input_file'])}: "
                                   f"原始尺寸 {result['original_size']}, "
                                   f"裁剪后尺寸 {result['clipped_size']}, "
                                   f"有效像素 {result['valid_pixels']:,}, "
                                   f"处理块数 {result['chunks_processed']}/{result['total_chunks']}")
                    else:
                        failed_files += 1
                        logging.error(f"✗ {os.path.basename(result['input_file'])}: {result['error']}")
                        
                except Exception as e:
                    failed_files += 1
                    logging.error(f"✗ {os.path.basename(input_file)}: 处理异常 - {e}")
    
    except Exception as e:
        logging.error(f"多进程处理过程中发生错误: {e}")
        return
    
    # 统计最终结果
    end_time = time.time()
    total_time = end_time - start_time
    
    logging.info("\n=== 处理总结 ===")
    logging.info(f"总处理时间: {total_time:.2f} 秒")
    logging.info(f"成功处理: {successful_files} 个文件")
    logging.info(f"处理失败: {failed_files} 个文件")
    logging.info(f"平均每文件处理时间: {total_time/len(tif_files):.2f} 秒")
    
    if failed_files == 0:
        logging.info("所有TIF文件裁剪完成！")
    else:
        logging.warning(f"有 {failed_files} 个文件处理失败，请检查错误信息")
    
    logging.info("根据非洲范围裁剪TIF数据处理完成")

if __name__ == "__main__":
    main()