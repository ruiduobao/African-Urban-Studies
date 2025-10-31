# -*- coding: utf-8 -*-
"""
统计矢量网格范围内栅格值为1的数量

功能说明：
1. 将矢量网格重投影到栅格坐标系
2. 使用分块处理策略节省内存（适用于40G内存限制）
3. 采用多进程并行计算加速处理
4. 统计每个网格内栅格值为1的像素数量
5. 输出CSV表格并更新矢量要素的count属性
6. 生成详细的处理日志

作者：锐多宝 (ruiduobao)
日期：2025年
"""

import os
import sys
import time
import logging
import pandas as pd
import numpy as np
import geopandas as gpd
import rasterio
from rasterio.mask import mask
from rasterio.warp import calculate_default_transform, reproject, Resampling
from shapely.geometry import box
from multiprocessing import Pool, cpu_count
from functools import partial
import warnings
warnings.filterwarnings('ignore')

# 设置文件路径
vector_path = r"F:\BaiduSyncdisk\论文\非洲城市发展和驱动力分析\制图\整体非洲不透水面格局\网格矢量\不透水面网格.shp"
raster_path = r"F:\BaiduSyncdisk\论文\非洲城市发展和驱动力分析\数据\GISA_不透水面\逐年GISA_裁剪非洲\GISA_Africa_2021_binary.tif"
output_dir = r"f:\BaiduSyncdisk\论文\非洲城市发展和驱动力分析\代码\基于GISA不透水面分析_2025.07.16\杂项\输出结果"
output_csv = os.path.join(output_dir, "网格栅格统计结果.csv")
output_shp = os.path.join(output_dir, "网格栅格统计结果.shp")
log_file = os.path.join(output_dir, "处理日志.log")

# 创建输出目录
os.makedirs(output_dir, exist_ok=True)

# 配置日志
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s - %(message)s',
    handlers=[
        logging.FileHandler(log_file, encoding='utf-8'),
        logging.StreamHandler(sys.stdout)
    ]
)
logger = logging.getLogger(__name__)

def check_files_exist():
    """检查输入文件是否存在"""
    logger.info("检查输入文件...")
    
    if not os.path.exists(vector_path):
        logger.error(f"矢量文件不存在: {vector_path}")
        return False
    
    if not os.path.exists(raster_path):
        logger.error(f"栅格文件不存在: {raster_path}")
        return False
    
    logger.info("输入文件检查完成")
    return True

def get_raster_info():
    """获取栅格文件的基本信息"""
    logger.info("读取栅格文件信息...")
    
    with rasterio.open(raster_path) as src:
        raster_crs = src.crs
        raster_bounds = src.bounds
        raster_transform = src.transform
        raster_shape = src.shape
        
    logger.info(f"栅格坐标系: {raster_crs}")
    logger.info(f"栅格范围: {raster_bounds}")
    logger.info(f"栅格尺寸: {raster_shape}")
    
    return raster_crs, raster_bounds, raster_transform, raster_shape

def reproject_vector_to_raster_crs(vector_gdf, target_crs):
    """将矢量数据重投影到栅格坐标系"""
    logger.info(f"矢量原始坐标系: {vector_gdf.crs}")
    
    if vector_gdf.crs != target_crs:
        logger.info(f"重投影矢量到栅格坐标系: {target_crs}")
        vector_gdf = vector_gdf.to_crs(target_crs)
    else:
        logger.info("矢量与栅格坐标系一致，无需重投影")
    
    return vector_gdf

def split_vector_into_chunks(vector_gdf, chunk_size=1000):
    """将矢量数据分块以节省内存"""
    total_features = len(vector_gdf)
    logger.info(f"总要素数量: {total_features}")
    logger.info(f"分块大小: {chunk_size}")
    
    chunks = []
    for i in range(0, total_features, chunk_size):
        chunk = vector_gdf.iloc[i:i+chunk_size].copy()
        chunk.reset_index(drop=True, inplace=True)
        chunks.append(chunk)
    
    logger.info(f"分为 {len(chunks)} 个块")
    return chunks

def count_raster_values_in_geometry(args):
    """统计单个几何体内栅格值为1的数量"""
    geometry, raster_path, feature_id = args
    
    try:
        with rasterio.open(raster_path) as src:
            # 使用几何体裁剪栅格
            out_image, out_transform = mask(src, [geometry], crop=True, nodata=0)
            
            # 统计值为1的像素数量
            count = np.sum(out_image == 1)
            
        return feature_id, count
    
    except Exception as e:
        logger.warning(f"处理要素 {feature_id} 时出错: {str(e)}")
        return feature_id, 0

def process_chunk_parallel(chunk, chunk_id, raster_path, num_processes=None):
    """并行处理单个数据块"""
    logger.info(f"开始处理第 {chunk_id + 1} 块，包含 {len(chunk)} 个要素")
    
    if num_processes is None:
        num_processes = min(cpu_count(), 8)  # 限制最大进程数
    
    # 准备参数列表
    args_list = []
    for idx, row in chunk.iterrows():
        args_list.append((row.geometry, raster_path, idx))
    
    # 使用多进程池处理
    start_time = time.time()
    
    with Pool(processes=num_processes) as pool:
        results = pool.map(count_raster_values_in_geometry, args_list)
    
    # 整理结果
    counts = {}
    for feature_id, count in results:
        counts[feature_id] = count
    
    # 将统计结果添加到数据框
    chunk['count'] = chunk.index.map(counts)
    
    processing_time = time.time() - start_time
    logger.info(f"第 {chunk_id + 1} 块处理完成，耗时: {processing_time:.2f} 秒")
    
    return chunk

def main():
    """主函数"""
    logger.info("=" * 60)
    logger.info("开始统计矢量网格范围内的栅格数量")
    logger.info("=" * 60)
    
    start_time = time.time()
    
    # 1. 检查文件存在性
    if not check_files_exist():
        logger.error("文件检查失败，程序退出")
        return
    
    # 2. 获取栅格信息
    raster_crs, raster_bounds, raster_transform, raster_shape = get_raster_info()
    
    # 3. 读取矢量数据
    logger.info("读取矢量数据...")
    vector_gdf = gpd.read_file(vector_path)
    logger.info(f"矢量要素数量: {len(vector_gdf)}")
    
    # 4. 重投影矢量到栅格坐标系
    vector_gdf = reproject_vector_to_raster_crs(vector_gdf, raster_crs)
    
    # 5. 分块处理
    chunk_size = 500  # 根据内存情况调整
    chunks = split_vector_into_chunks(vector_gdf, chunk_size)
    
    # 6. 并行处理每个块
    logger.info("开始并行处理各个数据块...")
    processed_chunks = []
    
    for i, chunk in enumerate(chunks):
        processed_chunk = process_chunk_parallel(chunk, i, raster_path)
        processed_chunks.append(processed_chunk)
        
        # 输出进度
        progress = (i + 1) / len(chunks) * 100
        logger.info(f"总体进度: {progress:.1f}% ({i + 1}/{len(chunks)})")
    
    # 7. 合并所有处理结果
    logger.info("合并处理结果...")
    result_gdf = pd.concat(processed_chunks, ignore_index=True)
    
    # 8. 输出统计信息
    total_count = result_gdf['count'].sum()
    max_count = result_gdf['count'].max()
    min_count = result_gdf['count'].min()
    mean_count = result_gdf['count'].mean()
    
    logger.info(f"统计完成！")
    logger.info(f"总像素数: {total_count:,}")
    logger.info(f"最大值: {max_count:,}")
    logger.info(f"最小值: {min_count:,}")
    logger.info(f"平均值: {mean_count:.2f}")
    
    # 9. 保存CSV结果
    logger.info(f"保存CSV结果到: {output_csv}")
    result_df = result_gdf.drop('geometry', axis=1)
    result_df.to_csv(output_csv, index=False, encoding='utf-8-sig')
    
    # 10. 保存更新后的矢量文件
    logger.info(f"保存更新后的矢量文件到: {output_shp}")
    result_gdf.to_file(output_shp, encoding='utf-8')
    
    # 11. 计算总耗时
    total_time = time.time() - start_time
    logger.info(f"处理完成！总耗时: {total_time:.2f} 秒 ({total_time/60:.1f} 分钟)")
    logger.info("=" * 60)

if __name__ == "__main__":
    main()

