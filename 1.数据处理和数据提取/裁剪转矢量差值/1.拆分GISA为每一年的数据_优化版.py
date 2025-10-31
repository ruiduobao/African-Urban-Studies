# -*- coding: utf-8 -*-
"""
目的：将GISA不透水面数据按年份拆分为二值化TIF文件（高性能优化版）
功能：
1. 读取原始GISA数据（像素值表示首次检测到不透水面的年份）
2. 根据年份-像素值对应表，为每个年份生成累积不透水面二值化图像
3. 使用多种优化策略大幅提升处理速度：
   - 批量处理多个数据块
   - 减少文件I/O操作次数
   - 优化内存使用
   - 并行写入多个年份文件
4. 输出LZW压缩的GeoTIFF文件

性能优化策略：
1. 批量读取和处理：一次读取多个块，减少I/O开销
2. 预分配文件：提前创建所有年份的输出文件，避免重复打开/关闭
3. 内存优化：使用更高效的数据类型和算法
4. 减少日志输出：降低日志频率，减少I/O开销
5. 向量化计算：使用NumPy的向量化操作替代循环

数据说明：
- 输入：F:\BaiduSyncdisk\论文\非洲城市发展和驱动力分析\数据\GISA_不透水面\镶嵌非洲\非洲_不透水面镶嵌_arcgis_等面积.tif
- 输出：F:\BaiduSyncdisk\论文\非洲城市发展和驱动力分析\数据\GISA_不透水面\逐年GISA
- 空间分辨率：30m
- 坐标系：EPSG:4326
- 格式：GeoTIFF

像素值对应年份表：
year: [1972, 1978, 1985, 1986, 1987, 1988, 1989, 1990, 1991, 1992, 1993, 1994, 1995, 1996, 1997, 1998, 1999, 2000, 2001, 2002, 2003, 2004, 2005, 2006, 2007, 2008, 2009, 2010, 2011, 2012, 2013, 2014, 2015, 2016, 2017, 2018, 2019, 2020, 2021]
pixel: [1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20, 21, 22, 23, 24, 25, 26, 27, 28, 29, 30, 31, 32, 33, 34, 35, 36, 37, 38, 39]

引用：
Ren, H., Huang, X., Yang, J., & Zhou, G. (2025). Improving 30-meter global impervious surface area (GISA) mapping: New method and dataset. ISPRS Journal of Photogrammetry and Remote Sensing, 220, 354-376.
"""

import os
import sys
import time
import logging
from datetime import datetime
import numpy as np
import rasterio
from rasterio.enums import Resampling
from concurrent.futures import ThreadPoolExecutor
from multiprocessing import cpu_count
import warnings
warnings.filterwarnings('ignore')

# 配置路径
INPUT_FILE = r"F:\BaiduSyncdisk\论文\非洲城市发展和驱动力分析\数据\GISA_不透水面\镶嵌非洲\非洲_不透水面镶嵌_arcgis_等面积.tif"
OUTPUT_DIR = r"F:\BaiduSyncdisk\论文\非洲城市发展和驱动力分析\数据\GISA_不透水面\逐年GISA"
LOG_DIR = os.path.join(OUTPUT_DIR, "logs")

# 年份-像素值对应表
YEAR_PIXEL_MAP = {
    1972: 1, 1978: 2, 1985: 3, 1986: 4, 1987: 5, 1988: 6, 1989: 7, 1990: 8,
    1991: 9, 1992: 10, 1993: 11, 1994: 12, 1995: 13, 1996: 14, 1997: 15, 1998: 16,
    1999: 17, 2000: 18, 2001: 19, 2002: 20, 2003: 21, 2004: 22, 2005: 23, 2006: 24,
    2007: 25, 2008: 26, 2009: 27, 2010: 28, 2011: 29, 2012: 30, 2013: 31, 2014: 32,
    2015: 33, 2016: 34, 2017: 35, 2018: 36, 2019: 37, 2020: 38, 2021: 39
}

# 像素值-年份对应表（反向映射）
PIXEL_YEAR_MAP = {v: k for k, v in YEAR_PIXEL_MAP.items()}

def setup_logging():
    """设置日志记录"""
    # 创建日志目录
    os.makedirs(LOG_DIR, exist_ok=True)
    
    # 设置日志文件名（包含时间戳）
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    log_file = os.path.join(LOG_DIR, f"gisa_split_optimized_{timestamp}.log")
    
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

def create_output_files(years, src_profile, output_dir):
    """预先创建所有年份的输出文件，避免重复打开/关闭文件"""
    output_files = {}
    
    # 配置输出文件参数
    profile = src_profile.copy()
    profile.update({
        'dtype': 'uint8',
        'compress': 'lzw',
        'tiled': True,
        'blockxsize': 512,
        'blockysize': 512,
        'BIGTIFF': 'YES'
    })
    
    # 为每个年份创建输出文件
    for year in years:
        output_file = os.path.join(output_dir, f"GISA_Africa_{year}_binary.tif")
        
        # 创建文件并添加元数据
        dst = rasterio.open(output_file, 'w', **profile)
        dst.update_tags(
            YEAR=str(year),
            DESCRIPTION=f"Binary impervious surface area for year {year} (cumulative)",
            SOURCE="GISA dataset",
            PROCESSING_DATE=datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
            PIXEL_VALUES="0=Non-impervious, 1=Impervious"
        )
        
        output_files[year] = dst
    
    return output_files

def process_single_chunk(args):
    """
    处理单个数据块的多进程函数
    
    参数:
        args: (chunk_data, chunk_info, years) 元组
    
    返回:
        dict: 处理结果
    """
    chunk_data, chunk_info, years = args
    start_row, chunk_height, width = chunk_info
    
    # 为当前块处理所有年份（逐年处理以节省内存）
    chunk_result = {}
    
    # 预先计算有效像素掩膜（像素值 > 0）
    valid_mask = chunk_data > 0
    total_pixels = chunk_data.size
    
    for year in years:
        try:
            # 获取目标像素值阈值
            target_pixel_value = YEAR_PIXEL_MAP[year]
            
            # 创建二值化掩膜：有效像素且 <= 阈值的区域为不透水面
            binary_chunk = np.where(
                valid_mask & (chunk_data <= target_pixel_value), 
                1, 0
            ).astype(np.uint8)
            
            # 计算统计信息
            impervious_pixels = np.sum(binary_chunk)
            
            # 存储结果
            chunk_result[year] = {
                'success': True,
                'binary_data': binary_chunk,
                'stats': {
                    'total_pixels': total_pixels,
                    'impervious_pixels': int(impervious_pixels),
                    'start_row': start_row,
                    'chunk_height': chunk_height
                }
            }
            
        except Exception as e:
            chunk_result[year] = {
                'success': False,
                'error': str(e),
                'binary_data': None,
                'stats': None
            }
    
    return chunk_result

def process_batch_chunks_multithread(chunk_data_batch, chunk_info_batch, years, num_threads):
    """
    多线程批量处理函数
    
    参数:
        chunk_data_batch: 批量数据块列表
        chunk_info_batch: 批量块信息列表
        years: 年份列表
        num_threads: 线程数
    
    返回:
        list: 批量处理结果
    """
    # 准备多线程参数
    thread_args = [(chunk_data, chunk_info, years) 
                   for chunk_data, chunk_info in zip(chunk_data_batch, chunk_info_batch)]
    
    # 使用线程池处理
    with ThreadPoolExecutor(max_workers=num_threads) as executor:
        batch_results = list(executor.map(process_single_chunk, thread_args))
    
    return batch_results

def write_batch_results_parallel(batch_results, chunk_info_batch, years, output_files):
    """
    并行写入批量处理结果到文件
    
    参数:
        batch_results: 批量处理结果
        chunk_info_batch: 批量块信息
        years: 年份列表
        output_files: 输出文件字典
    """
    def write_year_data(year):
        """写入单个年份的所有块数据"""
        dst = output_files[year]
        
        for chunk_result, chunk_info in zip(batch_results, chunk_info_batch):
            if chunk_result[year]['success']:
                start_row, chunk_height, width = chunk_info
                window = rasterio.windows.Window(0, start_row, width, chunk_height)
                dst.write(chunk_result[year]['binary_data'], 1, window=window)
    
    # 使用线程池并行写入不同年份的数据
    with ThreadPoolExecutor(max_workers=min(12, len(years))) as executor:
        executor.map(write_year_data, years)

def main():
    """
    主函数：执行GISA数据拆分处理（高性能优化版）
    """
    # 设置日志
    log_file = setup_logging()
    logging.info("开始GISA数据拆分处理（高性能优化版）")
    logging.info(f"日志文件: {log_file}")
    
    # 检查输入文件
    if not os.path.exists(INPUT_FILE):
        logging.error(f"输入文件不存在: {INPUT_FILE}")
        return
    
    # 创建输出目录
    os.makedirs(OUTPUT_DIR, exist_ok=True)
    logging.info(f"输出目录: {OUTPUT_DIR}")
    
    # 读取输入文件信息
    try:
        with rasterio.open(INPUT_FILE) as src:
            src_profile = src.profile
            height, width = src.height, src.width
            logging.info(f"输入文件信息:")
            logging.info(f"  - 尺寸: {width} x {height}")
            logging.info(f"  - 波段数: {src.count}")
            logging.info(f"  - 数据类型: {src.dtypes[0]}")
            logging.info(f"  - 坐标系: {src.crs}")
            logging.info(f"  - 地理范围: {src.bounds}")
    except Exception as e:
        logging.error(f"读取输入文件失败: {e}")
        return
    
    # 准备处理参数
    years = sorted(YEAR_PIXEL_MAP.keys())
    logging.info(f"将处理 {len(years)} 个年份: {years[0]}-{years[-1]}")
    
    # 优化分块参数：使用更小的块大小和线程池处理，避免Windows进程间通信问题
    chunk_size = 256   # 进一步减小块大小
    batch_size = 5     # 减少批量处理块数
    num_threads = min(cpu_count(), 12)  # 使用线程池替代进程池
    num_chunks = (height + chunk_size - 1) // chunk_size
    num_batches = (num_chunks + batch_size - 1) // batch_size
    
    logging.info(f"数据将分为 {num_chunks} 个块处理，每块 {chunk_size} 行")
    logging.info(f"使用批量处理，每批 {batch_size} 个块，共 {num_batches} 批")
    logging.info(f"使用多线程处理，线程数: {num_threads}")
    logging.info("使用向量化计算和并行I/O优化")
    
    # 开始处理
    start_time = time.time()
    
    # 初始化统计信息
    year_stats = {year: {'total_pixels': 0, 'impervious_pixels': 0, 'success': True, 'errors': []} for year in years}
    
    try:
        # 预先创建所有输出文件
        logging.info("创建输出文件...")
        output_files = create_output_files(years, src_profile, OUTPUT_DIR)
        
        # 打开输入文件进行批量读取
        with rasterio.open(INPUT_FILE) as src:
            # 批量处理数据
            for batch_idx in range(num_batches):
                batch_start_chunk = batch_idx * batch_size
                batch_end_chunk = min(batch_start_chunk + batch_size, num_chunks)
                current_batch_size = batch_end_chunk - batch_start_chunk
                
                logging.info(f"处理批次 {batch_idx + 1}/{num_batches}: 块 {batch_start_chunk + 1}-{batch_end_chunk}")
                
                # 读取当前批次的所有数据块
                chunk_data_batch = []
                chunk_info_batch = []
                
                for chunk_idx in range(batch_start_chunk, batch_end_chunk):
                    start_row = chunk_idx * chunk_size
                    end_row = min(start_row + chunk_size, height)
                    current_chunk_height = end_row - start_row
                    
                    # 定义读取窗口
                    window = rasterio.windows.Window(0, start_row, width, current_chunk_height)
                    
                    try:
                        # 读取数据块
                        chunk_data = src.read(1, window=window)
                        chunk_data_batch.append(chunk_data)
                        chunk_info_batch.append((start_row, current_chunk_height, width))
                    except Exception as e:
                        logging.error(f"读取块 {chunk_idx + 1} 失败: {e}")
                        continue
                
                if not chunk_data_batch:
                    logging.warning(f"批次 {batch_idx + 1} 没有成功读取任何数据块")
                    continue
                
                # 使用多线程批量处理
                try:
                    batch_results = process_batch_chunks_multithread(chunk_data_batch, chunk_info_batch, years, num_threads)
                    
                    # 并行写入结果
                    write_batch_results_parallel(batch_results, chunk_info_batch, years, output_files)
                    
                    # 更新统计信息
                    for chunk_result in batch_results:
                        for year in years:
                            if chunk_result[year]['success']:
                                stats = chunk_result[year]['stats']
                                year_stats[year]['total_pixels'] += stats['total_pixels']
                                year_stats[year]['impervious_pixels'] += stats['impervious_pixels']
                    
                    logging.info(f"批次 {batch_idx + 1} 处理完成")
                    
                except Exception as e:
                    logging.error(f"处理批次 {batch_idx + 1} 时发生错误: {e}")
                    for year in years:
                        year_stats[year]['success'] = False
                        year_stats[year]['errors'].append(f"批次 {batch_idx + 1} 处理失败: {str(e)}")
                
                # 释放内存
                del chunk_data_batch
        
        # 关闭所有输出文件
        logging.info("关闭输出文件...")
        for dst in output_files.values():
            dst.close()
        
        # 统计最终结果
        successful_years = sum(1 for year in years if year_stats[year]['success'])
        failed_years = len(years) - successful_years
        
        # 记录详细结果（减少日志输出以提高性能）
        logging.info("\n=== 处理结果详情 ===")
        for year in sorted(years):
            if year_stats[year]['success']:
                total_pixels = year_stats[year]['total_pixels']
                impervious_pixels = year_stats[year]['impervious_pixels']
                percentage = (impervious_pixels / total_pixels) * 100 if total_pixels > 0 else 0
                logging.info(f"年份 {year}: 成功处理，不透水面像素数: {impervious_pixels:,}, 占比: {percentage:.2f}%")
            else:
                logging.error(f"年份 {year}: 处理失败 - {'; '.join(year_stats[year]['errors'])}")
        
        # 记录总结
        end_time = time.time()
        total_time = end_time - start_time
        
        logging.info("\n=== 处理总结 ===")
        logging.info(f"总处理时间: {total_time:.2f} 秒")
        logging.info(f"成功处理: {successful_years} 个年份")
        logging.info(f"处理失败: {failed_years} 个年份")
        logging.info(f"平均每年处理时间: {total_time/len(years):.2f} 秒")
        logging.info(f"处理了 {num_chunks} 个数据块，{num_batches} 个批次")
        logging.info(f"平均处理速度: {(height * width * len(years)) / total_time / 1e6:.2f} 百万像素/秒")
        
        if failed_years == 0:
            logging.info("所有年份数据处理完成！")
        else:
            logging.warning(f"有 {failed_years} 个年份处理失败，请检查错误信息")
            
    except Exception as e:
        logging.error(f"主处理过程中发生错误: {e}")
        # 确保关闭所有文件
        try:
            for dst in output_files.values():
                dst.close()
        except:
            pass
        return
    
    logging.info("GISA数据拆分处理完成（高性能优化版）")

if __name__ == "__main__":
    main()