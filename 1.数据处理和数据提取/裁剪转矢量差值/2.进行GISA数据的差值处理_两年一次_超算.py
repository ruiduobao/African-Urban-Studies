# -*- coding: utf-8 -*-
"""
目的：对GISA不透水面数据进行差值处理，计算城市增长区域
功能：
1. 读取不同年份的二值化不透水面栅格文件
2. 根据指定时间间隔计算城市新增区域
3. 城市增长定义：起始年份为0（非建成区），结束年份为1（建成区）的像元
4. 使用分块多线程处理提升性能
5. 输出LZW压缩的GeoTIFF文件

核心算法：growth = (end_year_array == 1) & (start_year_array == 0)

时间间隔：
- 1978-1972, 1985-1978, 1990-1985
- 之后每隔5年：1995-1990, 2000-1995, ..., 2020-2015

输入数据：
- 输入文件夹：F:\BaiduSyncdisk\论文\非洲城市发展和驱动力分析\数据\GISA_不透水面\逐年GISA
- 文件格式：GISA_Africa_YYYY_binary.tif
- 像素值：0=非建成区，1=建成区

输出数据：
- 输出文件夹：F:\BaiduSyncdisk\论文\非洲城市发展和驱动力分析\数据\GISA_不透水面\GISA栅格差值数据
- 文件格式：Growth_YYYY_end-YYYY_start.tif
- 像素值：0=无变化，1=新增建成区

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
import rasterio
from rasterio.windows import Window
from concurrent.futures import ThreadPoolExecutor
from multiprocessing import cpu_count
from tqdm import tqdm
import warnings
# 过滤掉PROJ相关的警告，但保留其他重要警告
warnings.filterwarnings('ignore', category=UserWarning, module='rasterio')
warnings.filterwarnings('ignore', message='.*PROJ.*')
warnings.filterwarnings('ignore', message='.*proj_create_from_database.*')
warnings.filterwarnings('ignore', message='.*Cannot find proj.db.*')

# ==================== 配置参数 ====================

# 输入和输出路径配置
INPUT_DIR = Path(r"/work/home/chengrui1075/AFA_sci/data/GISA_clip")
OUTPUT_DIR = Path(r"/work/home/chengrui1075/AFA_sci/data/GISA栅格差值数据_2年一次")
LOG_DIR = OUTPUT_DIR / "logs"

# 时间间隔配置
TIME_INTERVALS = [
    (1987, 1985), (1989, 1987), (1991, 1989), (1993, 1991), (1995, 1993),
    (1997, 1995), (1999, 1997), (2001, 1999), (2003, 2001), (2005, 2003),
    (2007, 2005), (2009, 2007), (2011, 2009), (2013, 2011), (2015, 2013),
    (2017, 2015), (2019, 2017), (2021, 2019)
]
# 处理参数配置
CHUNK_SIZE = 10000  # 分块大小（行数）
MAX_THREADS = min(cpu_count(), 20)  # 最大线程数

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
    log_file = LOG_DIR / f"gisa_difference_processing_{timestamp}.log"
    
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

def process_chunk(args):
    """
    处理单个数据块的多线程函数
    
    参数:
        args: (start_data_chunk, end_data_chunk, chunk_info) 元组
    
    返回:
        tuple: (growth_chunk, chunk_info, stats)
    """
    start_data_chunk, end_data_chunk, chunk_info = args
    start_row, chunk_height, width = chunk_info
    
    try:
        # 核心算法：计算城市增长区域
        # 增长定义：起始年份为0（非建成区），结束年份为1（建成区）
        growth_chunk = ((end_data_chunk == 1) & (start_data_chunk == 0)).astype(np.uint8)
        
        # 计算统计信息
        total_pixels = growth_chunk.size
        growth_pixels = np.sum(growth_chunk)
        
        stats = {
            'total_pixels': total_pixels,
            'growth_pixels': int(growth_pixels),
            'start_row': start_row,
            'chunk_height': chunk_height
        }
        
        return growth_chunk, chunk_info, stats
        
    except Exception as e:
        logging.error(f"处理数据块 {start_row}-{start_row + chunk_height} 时发生错误: {e}")
        # 返回空数据块
        empty_chunk = np.zeros((chunk_height, width), dtype=np.uint8)
        stats = {
            'total_pixels': empty_chunk.size,
            'growth_pixels': 0,
            'start_row': start_row,
            'chunk_height': chunk_height,
            'error': str(e)
        }
        return empty_chunk, chunk_info, stats

def process_growth_calculation(start_year, end_year):
    """
    计算指定时间间隔的城市增长
    
    参数:
        start_year (int): 起始年份
        end_year (int): 结束年份
    
    返回:
        bool: 处理是否成功
    """
    # 构建输入文件路径
    start_file = INPUT_DIR / f"GISA_Africa_{start_year}_binary.tif"
    end_file = INPUT_DIR / f"GISA_Africa_{end_year}_binary.tif"
    
    # 构建输出文件路径
    output_file = OUTPUT_DIR / f"Growth_{end_year}-{start_year}.tif"
    
    # 检查输入文件是否存在
    if not start_file.exists():
        logging.error(f"起始年份文件不存在: {start_file}")
        return False
    
    if not end_file.exists():
        logging.error(f"结束年份文件不存在: {end_file}")
        return False
    
    logging.info(f"开始处理时间间隔: {end_year}-{start_year}")
    logging.info(f"  起始文件: {start_file.name}")
    logging.info(f"  结束文件: {end_file.name}")
    logging.info(f"  输出文件: {output_file.name}")
    
    try:
        # 设置环境变量以减少PROJ警告
        import os
        os.environ['PROJ_LIB'] = os.environ.get('PROJ_LIB', '')
        
        # 打开输入文件并获取元数据
        with rasterio.open(start_file) as start_src, rasterio.open(end_file) as end_src:
            # 验证两个文件的元数据是否一致
            if start_src.shape != end_src.shape:
                logging.error(f"文件尺寸不匹配: {start_src.shape} vs {end_src.shape}")
                return False
            
            if start_src.crs != end_src.crs:
                logging.error(f"坐标系不匹配: {start_src.crs} vs {end_src.crs}")
                return False
            
            # 获取栅格信息
            height, width = start_src.shape
            profile = start_src.profile.copy()
            
            # 更新输出文件配置
            profile.update({
                'dtype': 'uint8',
                'compress': 'lzw',
                'tiled': True,
                'blockxsize': 512,
                'blockysize': 512,
                'BIGTIFF': 'YES'
            })
            
            # 确保CRS信息得到保留（即使PROJ有警告）
            if start_src.crs is not None:
                profile['crs'] = start_src.crs
            
            logging.info(f"  输出文件CRS: {profile.get('crs', 'None')}")
            
            logging.info(f"  栅格尺寸: {width} x {height}")
            logging.info(f"  坐标系: {start_src.crs}")
            logging.info(f"  数据类型: {start_src.dtypes[0]}")
            
            # 计算分块参数
            num_chunks = (height + CHUNK_SIZE - 1) // CHUNK_SIZE
            logging.info(f"  将分为 {num_chunks} 个块处理，每块 {CHUNK_SIZE} 行")
            logging.info(f"  使用 {MAX_THREADS} 个线程并行处理")
            
            # 创建输出文件
            with rasterio.open(output_file, 'w', **profile) as dst:
                # 添加元数据
                dst.update_tags(
                    START_YEAR=str(start_year),
                    END_YEAR=str(end_year),
                    DESCRIPTION=f"Urban growth from {start_year} to {end_year}",
                    PROCESSING_DATE=datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
                    PIXEL_VALUES="0=No growth, 1=New urban area",
                    ALGORITHM="growth = (end_year == 1) & (start_year == 0)"
                )
                
                # 初始化统计信息
                total_growth_pixels = 0
                total_pixels = 0
                
                # 分块处理
                for chunk_idx in tqdm(range(num_chunks), desc=f"处理 {end_year}-{start_year}"):
                    start_row = chunk_idx * CHUNK_SIZE
                    end_row = min(start_row + CHUNK_SIZE, height)
                    current_chunk_height = end_row - start_row
                    
                    # 定义读取窗口
                    window = Window(0, start_row, width, current_chunk_height)
                    
                    # 读取数据块
                    start_data_chunk = start_src.read(1, window=window)
                    end_data_chunk = end_src.read(1, window=window)
                    
                    # 准备多线程处理参数
                    chunk_info = (start_row, current_chunk_height, width)
                    
                    # 如果块数较少，直接处理；否则使用多线程
                    if num_chunks <= 4:
                        # 直接处理
                        growth_chunk, _, stats = process_chunk((start_data_chunk, end_data_chunk, chunk_info))
                        
                        # 写入结果
                        dst.write(growth_chunk, 1, window=window)
                        
                        # 更新统计信息
                        total_growth_pixels += stats['growth_pixels']
                        total_pixels += stats['total_pixels']
                        
                    else:
                        # 使用多线程处理（将当前块进一步细分）
                        sub_chunk_size = max(64, current_chunk_height // MAX_THREADS)
                        sub_chunks = []
                        
                        for sub_start in range(0, current_chunk_height, sub_chunk_size):
                            sub_end = min(sub_start + sub_chunk_size, current_chunk_height)
                            sub_height = sub_end - sub_start
                            
                            sub_start_data = start_data_chunk[sub_start:sub_end, :]
                            sub_end_data = end_data_chunk[sub_start:sub_end, :]
                            sub_info = (start_row + sub_start, sub_height, width)
                            
                            sub_chunks.append((sub_start_data, sub_end_data, sub_info))
                        
                        # 多线程处理子块
                        with ThreadPoolExecutor(max_workers=MAX_THREADS) as executor:
                            results = list(executor.map(process_chunk, sub_chunks))
                        
                        # 合并结果并写入
                        combined_chunk = np.zeros((current_chunk_height, width), dtype=np.uint8)
                        
                        for growth_sub_chunk, sub_info, stats in results:
                            sub_start_row = sub_info[0] - start_row
                            sub_height = sub_info[1]
                            combined_chunk[sub_start_row:sub_start_row + sub_height, :] = growth_sub_chunk
                            
                            # 更新统计信息
                            total_growth_pixels += stats['growth_pixels']
                            total_pixels += stats['total_pixels']
                        
                        # 写入合并后的结果
                        dst.write(combined_chunk, 1, window=window)
                
                # 计算增长比例
                growth_percentage = (total_growth_pixels / total_pixels) * 100 if total_pixels > 0 else 0
                
                logging.info(f"  处理完成: {end_year}-{start_year}")
                logging.info(f"  总像素数: {total_pixels:,}")
                logging.info(f"  新增城市像素数: {total_growth_pixels:,}")
                logging.info(f"  新增比例: {growth_percentage:.4f}%")
                logging.info(f"  输出文件: {output_file}")
                
        return True
        
    except Exception as e:
        logging.error(f"处理时间间隔 {end_year}-{start_year} 时发生错误: {e}")
        return False

# ==================== 主函数 ====================

def main():
    """
    主函数：执行GISA数据差值处理
    """
    # 设置日志
    log_file = setup_logging()
    logging.info("开始GISA数据差值处理")
    logging.info(f"日志文件: {log_file}")
    
    # 检查输入目录
    if not INPUT_DIR.exists():
        logging.error(f"输入目录不存在: {INPUT_DIR}")
        return
    
    # 创建输出目录
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    logging.info(f"输入目录: {INPUT_DIR}")
    logging.info(f"输出目录: {OUTPUT_DIR}")
    
    # 显示处理配置
    logging.info(f"分块大小: {CHUNK_SIZE} 行")
    logging.info(f"最大线程数: {MAX_THREADS}")
    logging.info(f"将处理 {len(TIME_INTERVALS)} 个时间间隔")
    
    # 显示时间间隔列表
    logging.info("时间间隔列表:")
    for i, (end_year, start_year) in enumerate(TIME_INTERVALS, 1):
        logging.info(f"  {i:2d}. {end_year}-{start_year}")
    
    # 开始处理
    start_time = time.time()
    successful_intervals = 0
    failed_intervals = 0
    
    # 使用tqdm显示总体进度
    for end_year, start_year in tqdm(TIME_INTERVALS, desc="总体进度"):
        success = process_growth_calculation(start_year, end_year)
        
        if success:
            successful_intervals += 1
        else:
            failed_intervals += 1
            logging.error(f"时间间隔 {end_year}-{start_year} 处理失败")
    
    # 处理完成统计
    end_time = time.time()
    total_time = end_time - start_time
    
    logging.info("\n=== 处理总结 ===")
    logging.info(f"总处理时间: {total_time:.2f} 秒")
    logging.info(f"成功处理: {successful_intervals} 个时间间隔")
    logging.info(f"处理失败: {failed_intervals} 个时间间隔")
    logging.info(f"平均每个间隔处理时间: {total_time/len(TIME_INTERVALS):.2f} 秒")
    
    if failed_intervals == 0:
        logging.info("所有时间间隔处理完成！")
    else:
        logging.warning(f"有 {failed_intervals} 个时间间隔处理失败，请检查错误信息")
    
    logging.info("GISA数据差值处理完成")

if __name__ == "__main__":
    main()