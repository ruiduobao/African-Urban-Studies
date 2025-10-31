# -*- coding: utf-8 -*-
"""
目的：统计每个城市在1972-2021年期间的不透水面像素个数
功能：
1. 读取城市ID栅格文件和各年份的GISA不透水面二值化数据
2. 对每个城市(城市ID区域)统计不同年份的不透水面像素数量
3. 使用多进程处理，提高分析速度
4. 分块读取数据，避免内存溢出
5. 输出CSV格式统计结果

输入数据：
- 城市ID栅格：F:\BaiduSyncdisk\论文\非洲城市发展和驱动力分析\数据\处理结果\GASA_新的统计_2025.07.16\城市矢量数据\city_id_raster.tif
- GISA不透水面数据：F:\BaiduSyncdisk\论文\非洲城市发展和驱动力分析\数据\GISA_不透水面\逐年GISA\GISA_Africa_{year}_binary.tif

输出数据：
- 详细统计结果：imperv_pixels_stats_1972_2021.csv
- 简要统计结果：imperv_pixels_summary_1972_2021.csv

作者：锐多宝 (ruiduobao)
日期：2025-07-17
版本：v1.0
"""

import os
import sys
import time
import logging
from datetime import datetime
import numpy as np
from osgeo import gdal
import pandas as pd
import multiprocessing as mp
from functools import partial
from tqdm import tqdm
import psutil
import warnings
warnings.filterwarnings('ignore')

# 启用GDAL异常
gdal.UseExceptions()

# ==================== 配置参数 ====================

# 输入文件路径配置
CITY_RASTER_PATH = r"F:\BaiduSyncdisk\论文\非洲城市发展和驱动力分析\数据\处理结果\GASA_新的统计_2025.07.16\城市矢量数据\city_id_raster.tif"
GISA_DATA_DIR = r"F:\BaiduSyncdisk\论文\非洲城市发展和驱动力分析\数据\GISA_不透水面\逐年GISA"

# 输出文件路径配置
OUTPUT_DIR = r"f:\BaiduSyncdisk\论文\非洲城市发展和驱动力分析\代码\基于GISA不透水面分析_2025.07.16\1.数据处理和数据提取\计算每个城市不透水面变化情况"
STATS_CSV_PATH = os.path.join(OUTPUT_DIR, "imperv_pixels_stats_1972_2021.csv")
SUMMARY_CSV_PATH = os.path.join(OUTPUT_DIR, "imperv_pixels_summary_1972_2021.csv")
LOG_DIR = os.path.join(OUTPUT_DIR, "logs")

# 年份范围配置（根据GISA数据的年份-像素值对应表）
YEAR_LIST = [1972, 1978, 1985, 1986, 1987, 1988, 1989, 1990, 1991, 1992, 1993, 1994, 1995, 1996, 1997, 1998, 1999, 2000, 2001, 2002, 2003, 2004, 2005, 2006, 2007, 2008, 2009, 2010, 2011, 2012, 2013, 2014, 2015, 2016, 2017, 2018, 2019, 2020, 2021]

# 处理参数配置
BLOCK_SIZE = 8000  # 分块大小（像素）

# 根据系统内存状况调整进程数
available_memory_gb = psutil.virtual_memory().available / (1024**3)
memory_per_process_gb = (BLOCK_SIZE * BLOCK_SIZE * 8 * 2) / (1024**3)  # 预估内存需求
safe_processes = max(1, int(available_memory_gb / (memory_per_process_gb * 1.5)))
NUM_PROCESSES = min(safe_processes, max(1, mp.cpu_count() - 1))

# GDAL性能优化配置
gdal.SetConfigOption('GDAL_CACHEMAX', '2048')
gdal.SetConfigOption('VSI_CACHE', 'TRUE')
gdal.SetConfigOption('GDAL_DISABLE_READDIR_ON_OPEN', 'TRUE')

# ==================== 日志配置 ====================

def setup_logging():
    """
    设置日志记录系统
    
    返回:
        str: 日志文件路径
    """
    # 创建日志目录
    os.makedirs(LOG_DIR, exist_ok=True)
    
    # 设置日志文件名（包含时间戳）
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    log_file = os.path.join(LOG_DIR, f"imperv_pixels_stats_{timestamp}.log")
    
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

# ==================== 核心处理函数 ====================

def check_input_files():
    """
    检查输入文件是否存在
    
    返回:
        tuple: (城市栅格是否存在, 存在的GISA文件列表)
    """
    # 检查城市栅格文件
    city_exists = os.path.exists(CITY_RASTER_PATH)
    if not city_exists:
        logging.error(f"城市栅格文件不存在: {CITY_RASTER_PATH}")
    
    # 检查GISA数据文件
    existing_gisa_files = []
    missing_years = []
    
    for year in YEAR_LIST:
        gisa_file = os.path.join(GISA_DATA_DIR, f"GISA_Africa_{year}_binary.tif")
        if os.path.exists(gisa_file):
            existing_gisa_files.append((year, gisa_file))
        else:
            missing_years.append(year)
    
    if missing_years:
        logging.warning(f"以下年份的GISA文件不存在: {missing_years}")
    
    logging.info(f"找到 {len(existing_gisa_files)} 个GISA文件，年份范围: {existing_gisa_files[0][0]}-{existing_gisa_files[-1][0]}")
    
    return city_exists, existing_gisa_files

def get_raster_info(raster_path):
    """
    获取栅格文件的基本信息
    
    参数:
        raster_path (str): 栅格文件路径
    
    返回:
        dict: 栅格信息字典
    """
    ds = gdal.Open(raster_path)
    if ds is None:
        raise ValueError(f"无法打开栅格文件: {raster_path}")
    
    info = {
        'width': ds.RasterXSize,
        'height': ds.RasterYSize,
        'bands': ds.RasterCount,
        'projection': ds.GetProjection(),
        'geotransform': ds.GetGeoTransform(),
        'nodata': ds.GetRasterBand(1).GetNoDataValue()
    }
    
    ds = None
    return info

def process_block(block_info, city_raster_path, gisa_files, temp_dir):
    """
    处理单个栅格块的函数
    
    参数:
        block_info: (x_offset, y_offset, x_size, y_size) 块信息
        city_raster_path: 城市栅格文件路径
        gisa_files: GISA文件列表 [(year, file_path), ...]
        temp_dir: 临时文件目录
    
    返回:
        tuple: 处理结果
    """
    x_offset, y_offset, x_size, y_size = block_info
    
    # 为该进程创建唯一的临时文件名
    process_id = os.getpid()
    temp_csv = os.path.join(temp_dir, f"temp_stats_{x_offset}_{y_offset}_{process_id}.csv")
    
    try:
        # 打开城市栅格数据
        city_ds = gdal.Open(city_raster_path)
        city_band = city_ds.GetRasterBand(1)
        city_nodata = city_band.GetNoDataValue()
        
        # 读取当前块的城市ID数据
        city_data = city_band.ReadAsArray(x_offset, y_offset, x_size, y_size)
        
        # 获取当前块中的唯一城市ID
        block_unique_cities = np.unique(city_data)
        
        # 移除nodata值
        if city_nodata is not None and city_nodata in block_unique_cities:
            block_unique_cities = block_unique_cities[block_unique_cities != city_nodata]
        
        # 如果当前块没有有效的城市ID，跳过
        if len(block_unique_cities) == 0:
            city_ds = None
            return (x_offset, y_offset, 0, 0, 0)
        
        # 初始化局部统计字典
        local_stats_dict = {}
        for city_id in block_unique_cities:
            local_stats_dict[int(city_id)] = {
                'City_ID': int(city_id),
                'Total_Pixels': 0
            }
            # 为每个年份创建计数字段
            for year, _ in gisa_files:
                local_stats_dict[int(city_id)][f'Imperv_Pixels_{year}'] = 0
        
        # 处理每个年份的GISA数据
        for year, gisa_file in gisa_files:
            try:
                # 打开GISA数据
                gisa_ds = gdal.Open(gisa_file)
                gisa_band = gisa_ds.GetRasterBand(1)
                
                # 读取当前块的GISA数据
                gisa_data = gisa_band.ReadAsArray(x_offset, y_offset, x_size, y_size)
                
                # 对每个城市ID进行统计
                for city_id in block_unique_cities:
                    # 创建该城市ID的掩码
                    city_mask = (city_data == city_id)
                    
                    # 获取这个城市区域内的GISA值
                    city_gisa_values = gisa_data[city_mask]
                    
                    # 统计不透水面像素数（值为1的像素）
                    imperv_pixels = np.sum(city_gisa_values == 1)
                    local_stats_dict[int(city_id)][f'Imperv_Pixels_{year}'] += imperv_pixels
                    
                    # 只在第一个年份时统计总像素数
                    if year == gisa_files[0][0]:
                        local_stats_dict[int(city_id)]['Total_Pixels'] += len(city_gisa_values)
                
                gisa_ds = None
                del gisa_data
                
            except Exception as e:
                logging.error(f"处理年份 {year} 的块({x_offset},{y_offset})时出错: {e}")
                continue
        
        # 转换为DataFrame并保存为临时CSV
        if local_stats_dict:
            stats_df = pd.DataFrame(list(local_stats_dict.values()))
            stats_df.to_csv(temp_csv, index=False)
        
        # 关闭数据源
        city_ds = None
        del city_data
        
        return (x_offset, y_offset, len(block_unique_cities), x_size * y_size, len(local_stats_dict))
        
    except Exception as e:
        error_msg = f"处理块({x_offset},{y_offset})时出错: {str(e)}"
        logging.error(error_msg)
        return (x_offset, y_offset, 0, 0, 0, error_msg)

def merge_stats_files(temp_dir, gisa_files, output_csv_path, summary_csv_path):
    """
    合并所有临时统计CSV文件
    
    参数:
        temp_dir: 临时文件目录
        gisa_files: GISA文件列表
        output_csv_path: 详细输出文件路径
        summary_csv_path: 简要输出文件路径
    """
    import glob
    
    all_csv_files = glob.glob(os.path.join(temp_dir, "temp_stats_*.csv"))
    if not all_csv_files:
        logging.warning("没有找到临时CSV文件")
        return
    
    logging.info(f"合并 {len(all_csv_files)} 个临时CSV文件...")
    
    # 批量合并CSV文件
    batch_size = 20
    result_df = None
    
    for i in range(0, len(all_csv_files), batch_size):
        batch_files = all_csv_files[i:i+batch_size]
        logging.info(f"处理批次 {i//batch_size + 1}/{(len(all_csv_files) + batch_size - 1)//batch_size}")
        
        # 读取当前批次的CSV文件
        dfs = []
        for csv_file in batch_files:
            try:
                df = pd.read_csv(csv_file)
                if not df.empty:
                    dfs.append(df)
            except Exception as e:
                logging.error(f"读取文件 {csv_file} 时出错: {e}")
        
        if not dfs:
            continue
        
        # 合并当前批次
        batch_df = pd.concat(dfs, ignore_index=True)
        
        # 按City_ID分组并聚合
        batch_grouped = batch_df.groupby('City_ID')
        batch_result = []
        
        for city_id, group in batch_grouped:
            result = {'City_ID': int(city_id)}
            result['Total_Pixels'] = group['Total_Pixels'].sum()
            
            # 合并每个年份的不透水面像素数
            for year, _ in gisa_files:
                result[f'Imperv_Pixels_{year}'] = group[f'Imperv_Pixels_{year}'].sum()
            
            batch_result.append(result)
        
        batch_result_df = pd.DataFrame(batch_result)
        
        # 与之前的结果合并
        if result_df is None:
            result_df = batch_result_df
        else:
            result_df = pd.concat([result_df, batch_result_df], ignore_index=True)
            agg_dict = {'Total_Pixels': 'sum'}
            for year, _ in gisa_files:
                agg_dict[f'Imperv_Pixels_{year}'] = 'sum'
            result_df = result_df.groupby('City_ID').agg(agg_dict).reset_index()
        
        # 释放内存
        del dfs, batch_df, batch_result, batch_result_df
    
    # 计算额外指标
    if result_df is not None:
        # 计算各年份不透水面占比
        for year, _ in gisa_files:
            result_df[f'Imperv_Ratio_{year}'] = result_df[f'Imperv_Pixels_{year}'] / result_df['Total_Pixels'] * 100
        
        # 计算不透水面增长情况
        years = [year for year, _ in gisa_files]
        if len(years) > 1:
            # 计算总增长
            result_df['Total_Growth'] = result_df[f'Imperv_Pixels_{years[-1]}'] - result_df[f'Imperv_Pixels_{years[0]}']
            
            # 计算增长率
            result_df['Growth_Rate'] = (result_df[f'Imperv_Pixels_{years[-1]}'] / (result_df[f'Imperv_Pixels_{years[0]}'] + 1) - 1) * 100
        
        # 保存详细结果
        result_df.to_csv(output_csv_path, index=False)
        logging.info(f"详细统计结果保存到: {output_csv_path}")
        
        # 创建简要摘要
        summary_columns = ['City_ID', 'Total_Pixels']
        summary_columns.extend([f'Imperv_Pixels_{year}' for year, _ in gisa_files[:5]])  # 只保留前5个年份
        summary_columns.extend([f'Imperv_Pixels_{year}' for year, _ in gisa_files[-5:]])  # 和后5个年份
        
        if 'Total_Growth' in result_df.columns:
            summary_columns.extend(['Total_Growth', 'Growth_Rate'])
        
        # 去重
        summary_columns = list(dict.fromkeys(summary_columns))
        
        summary_df = result_df[summary_columns].copy()
        summary_df.to_csv(summary_csv_path, index=False)
        logging.info(f"简要统计结果保存到: {summary_csv_path}")
        
        # 输出统计摘要
        logging.info(f"\n=== 统计摘要 ===")
        logging.info(f"处理城市数量: {len(result_df)}")
        logging.info(f"平均总像素数: {result_df['Total_Pixels'].mean():.0f}")
        if len(years) > 1:
            logging.info(f"平均不透水面增长: {result_df['Total_Growth'].mean():.0f} 像素")
            logging.info(f"平均增长率: {result_df['Growth_Rate'].mean():.2f}%")
    else:
        logging.error("合并过程中未产生有效数据")

def clean_temp_files(temp_dir):
    """
    清理临时文件
    
    参数:
        temp_dir: 临时文件目录
    """
    import glob
    for temp_file in glob.glob(os.path.join(temp_dir, "temp_stats_*.csv")):
        try:
            os.remove(temp_file)
        except:
            pass

# ==================== 主程序 ====================

def main():
    """
    主函数：执行城市不透水面像素统计
    """
    # 设置日志
    log_file = setup_logging()
    logging.info("="*80)
    logging.info("统计每个城市在1972-2021年期间的不透水面像素个数")
    logging.info("="*80)
    logging.info(f"日志文件: {log_file}")
    logging.info(f"可用内存: {available_memory_gb:.2f} GB")
    logging.info(f"使用进程数: {NUM_PROCESSES}")
    
    # 创建输出目录
    os.makedirs(OUTPUT_DIR, exist_ok=True)
    
    try:
        # 1. 检查输入文件
        logging.info("检查输入文件...")
        city_exists, gisa_files = check_input_files()
        
        if not city_exists:
            logging.error("城市栅格文件不存在，无法继续处理")
            return
        
        if not gisa_files:
            logging.error("没有找到任何GISA文件，无法继续处理")
            return
        
        # 2. 获取栅格信息
        logging.info("获取栅格信息...")
        city_info = get_raster_info(CITY_RASTER_PATH)
        gisa_info = get_raster_info(gisa_files[0][1])
        
        logging.info(f"城市栅格尺寸: {city_info['width']} x {city_info['height']}")
        logging.info(f"GISA栅格尺寸: {gisa_info['width']} x {gisa_info['height']}")
        
        # 验证栅格尺寸是否一致
        if (city_info['width'] != gisa_info['width']) or (city_info['height'] != gisa_info['height']):
            logging.error("城市栅格和GISA栅格的尺寸不一致，无法处理")
            return
        
        # 3. 准备分块处理
        width, height = city_info['width'], city_info['height']
        blocks = []
        
        for y_offset in range(0, height, BLOCK_SIZE):
            y_size = min(BLOCK_SIZE, height - y_offset)
            for x_offset in range(0, width, BLOCK_SIZE):
                x_size = min(BLOCK_SIZE, width - x_offset)
                blocks.append((x_offset, y_offset, x_size, y_size))
        
        total_blocks = len(blocks)
        logging.info(f"将使用 {BLOCK_SIZE}x{BLOCK_SIZE} 像素的块进行处理")
        logging.info(f"总块数: {total_blocks}")
        
        # 4. 创建临时目录
        temp_dir = os.path.join(OUTPUT_DIR, "temp_stats")
        os.makedirs(temp_dir, exist_ok=True)
        
        # 5. 多进程处理
        logging.info("开始多进程处理...")
        start_time = time.time()
        
        process_func = partial(
            process_block,
            city_raster_path=CITY_RASTER_PATH,
            gisa_files=gisa_files,
            temp_dir=temp_dir
        )
        
        with mp.Pool(processes=NUM_PROCESSES) as pool:
            results = list(tqdm(
                pool.imap_unordered(process_func, blocks),
                total=total_blocks,
                desc="处理块"
            ))
        
        # 6. 统计处理结果
        total_processed = sum(result[3] for result in results if len(result) >= 4)
        total_cities = sum(result[2] for result in results if len(result) >= 3)
        failed_blocks = [result for result in results if len(result) >= 6]
        
        if failed_blocks:
            logging.warning(f"有 {len(failed_blocks)} 个块处理失败")
        
        # 7. 合并结果
        logging.info("合并处理结果...")
        merge_stats_files(temp_dir, gisa_files, STATS_CSV_PATH, SUMMARY_CSV_PATH)
        
        # 8. 清理临时文件
        logging.info("清理临时文件...")
        clean_temp_files(temp_dir)
        
        # 9. 输出总结
        elapsed_time = time.time() - start_time
        logging.info(f"\n=== 处理完成 ===")
        logging.info(f"总耗时: {elapsed_time:.2f}秒 ({elapsed_time/60:.2f}分钟)")
        logging.info(f"处理像素数: {total_processed:,}")
        logging.info(f"处理城市数: {total_cities}")
        logging.info(f"处理年份数: {len(gisa_files)}")
        logging.info(f"详细结果: {STATS_CSV_PATH}")
        logging.info(f"简要结果: {SUMMARY_CSV_PATH}")
        
    except Exception as e:
        logging.error(f"处理过程中发生错误: {e}")
        import traceback
        logging.error(traceback.format_exc())
        sys.exit(1)
    finally:
        # 确保清理临时文件
        try:
            temp_dir = os.path.join(OUTPUT_DIR, "temp_stats")
            clean_temp_files(temp_dir)
        except:
            pass

if __name__ == "__main__":
    # 在Windows上需要添加这一行以支持多进程
    mp.freeze_support()
    main()