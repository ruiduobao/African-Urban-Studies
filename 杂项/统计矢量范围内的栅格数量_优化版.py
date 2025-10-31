# -*- coding: utf-8 -*-
"""
统计矢量网格范围内栅格值为1的数量 - 优化版

优化策略：
1. 使用rasterstats库进行更高效的栅格统计
2. 增大分块大小减少I/O开销
3. 优化内存使用和并行处理
4. 添加进度条显示
5. 支持断点续传功能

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
from rasterstats import zonal_stats
from multiprocessing import Pool, cpu_count
import warnings
from tqdm import tqdm
import pickle
warnings.filterwarnings('ignore')

# 设置文件路径
vector_path = r"F:\BaiduSyncdisk\论文\非洲城市发展和驱动力分析\制图\整体非洲不透水面格局\网格矢量\不透水面网格.shp"
raster_path = r"F:\BaiduSyncdisk\论文\非洲城市发展和驱动力分析\数据\GISA_不透水面\逐年GISA_裁剪非洲\GISA_Africa_2021_binary.tif"
output_dir = r"f:\BaiduSyncdisk\论文\非洲城市发展和驱动力分析\代码\基于GISA不透水面分析_2025.07.16\杂项\输出结果"
output_csv = os.path.join(output_dir, "网格栅格统计结果_优化版.csv")
output_shp = os.path.join(output_dir, "网格栅格统计结果_优化版.shp")
log_file = os.path.join(output_dir, "处理日志_优化版.log")
checkpoint_file = os.path.join(output_dir, "处理进度.pkl")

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

def process_chunk_with_rasterstats(chunk_data):
    """使用rasterstats处理数据块"""
    chunk, chunk_id, raster_path = chunk_data
    
    try:
        # 使用rasterstats进行高效统计
        # 统计值为1的像素数量
        stats = zonal_stats(
            chunk.geometry, 
            raster_path, 
            stats=['sum'],
            nodata=0,
            all_touched=True
        )
        
        # 提取统计结果
        counts = [stat['sum'] if stat['sum'] is not None else 0 for stat in stats]
        
        # 添加到数据框
        result_chunk = chunk.copy()
        result_chunk['count'] = counts
        
        return chunk_id, result_chunk
        
    except Exception as e:
        logger.error(f"处理第 {chunk_id + 1} 块时出错: {str(e)}")
        # 返回空结果
        result_chunk = chunk.copy()
        result_chunk['count'] = 0
        return chunk_id, result_chunk

def save_checkpoint(processed_chunks, chunk_index):
    """保存处理进度"""
    checkpoint_data = {
        'processed_chunks': processed_chunks,
        'chunk_index': chunk_index,
        'timestamp': time.time()
    }
    
    with open(checkpoint_file, 'wb') as f:
        pickle.dump(checkpoint_data, f)
    
    logger.info(f"已保存进度检查点: 第 {chunk_index + 1} 块")

def load_checkpoint():
    """加载处理进度"""
    if os.path.exists(checkpoint_file):
        try:
            with open(checkpoint_file, 'rb') as f:
                checkpoint_data = pickle.load(f)
            
            logger.info(f"找到进度检查点: 第 {checkpoint_data['chunk_index'] + 1} 块")
            return checkpoint_data['processed_chunks'], checkpoint_data['chunk_index']
        
        except Exception as e:
            logger.warning(f"加载检查点失败: {str(e)}")
    
    return [], -1

def main():
    """主函数"""
    logger.info("=" * 60)
    logger.info("开始统计矢量网格范围内的栅格数量 - 优化版")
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
    logger.info(f"矢量要素数量: {len(vector_gdf):,}")
    
    # 4. 重投影矢量到栅格坐标系
    vector_gdf = reproject_vector_to_raster_crs(vector_gdf, raster_crs)
    
    # 5. 分块处理 - 增大块大小以提高效率
    chunk_size = 2000  # 增大块大小
    total_features = len(vector_gdf)
    num_chunks = (total_features + chunk_size - 1) // chunk_size
    
    logger.info(f"分块大小: {chunk_size:,}")
    logger.info(f"总块数: {num_chunks:,}")
    
    # 6. 检查是否有断点续传
    processed_chunks, start_chunk_index = load_checkpoint()
    
    if start_chunk_index >= 0:
        logger.info(f"从第 {start_chunk_index + 2} 块开始继续处理")
    else:
        logger.info("开始全新处理")
        start_chunk_index = -1
    
    # 7. 处理各个块
    logger.info("开始处理数据块...")
    
    # 使用进度条
    with tqdm(total=num_chunks, desc="处理进度", unit="块") as pbar:
        
        # 如果有断点续传，更新进度条
        if start_chunk_index >= 0:
            pbar.update(start_chunk_index + 1)
        
        for i in range(start_chunk_index + 1, num_chunks):
            # 获取当前块
            start_idx = i * chunk_size
            end_idx = min((i + 1) * chunk_size, total_features)
            chunk = vector_gdf.iloc[start_idx:end_idx].copy()
            chunk.reset_index(drop=True, inplace=True)
            
            # 处理当前块
            chunk_start_time = time.time()
            
            try:
                # 使用rasterstats进行统计
                stats = zonal_stats(
                    chunk.geometry, 
                    raster_path, 
                    stats=['sum'],
                    nodata=0,
                    all_touched=True
                )
                
                # 提取统计结果
                counts = [stat['sum'] if stat['sum'] is not None else 0 for stat in stats]
                chunk['count'] = counts
                
                processed_chunks.append(chunk)
                
                chunk_time = time.time() - chunk_start_time
                
                # 更新进度条
                pbar.update(1)
                pbar.set_postfix({
                    '当前块': f"{i+1}/{num_chunks}",
                    '块耗时': f"{chunk_time:.1f}s",
                    '要素数': len(chunk)
                })
                
                # 每处理10个块保存一次检查点
                if (i + 1) % 10 == 0:
                    save_checkpoint(processed_chunks, i)
                
            except Exception as e:
                logger.error(f"处理第 {i + 1} 块时出错: {str(e)}")
                # 添加空结果
                chunk['count'] = 0
                processed_chunks.append(chunk)
                pbar.update(1)
    
    # 8. 合并所有处理结果
    logger.info("合并处理结果...")
    result_gdf = pd.concat(processed_chunks, ignore_index=True)
    
    # 9. 输出统计信息
    total_count = result_gdf['count'].sum()
    max_count = result_gdf['count'].max()
    min_count = result_gdf['count'].min()
    mean_count = result_gdf['count'].mean()
    
    logger.info(f"统计完成！")
    logger.info(f"总像素数: {total_count:,}")
    logger.info(f"最大值: {max_count:,}")
    logger.info(f"最小值: {min_count:,}")
    logger.info(f"平均值: {mean_count:.2f}")
    
    # 10. 保存CSV结果
    logger.info(f"保存CSV结果到: {output_csv}")
    result_df = result_gdf.drop('geometry', axis=1)
    result_df.to_csv(output_csv, index=False, encoding='utf-8-sig')
    
    # 11. 保存更新后的矢量文件
    logger.info(f"保存更新后的矢量文件到: {output_shp}")
    result_gdf.to_file(output_shp, encoding='utf-8')
    
    # 12. 清理检查点文件
    if os.path.exists(checkpoint_file):
        os.remove(checkpoint_file)
        logger.info("已清理检查点文件")
    
    # 13. 计算总耗时
    total_time = time.time() - start_time
    logger.info(f"处理完成！总耗时: {total_time:.2f} 秒 ({total_time/60:.1f} 分钟)")
    logger.info("=" * 60)

if __name__ == "__main__":
    main()