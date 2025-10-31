#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
统计GISA不透水面数据的像素个数和面积

目的：
1. 统计指定目录下所有年份GISA不透水面数据中像素值为1的个数
2. 计算每年的不透水面面积（基于给定的像素大小）
3. 使用分块读取方式防止内存溢出
4. 输出结果为CSV表格

作者：锐多宝 (ruiduobao)
日期：2025年
"""

import os
import glob
import pandas as pd
import numpy as np
from osgeo import gdal
import re
from datetime import datetime
import logging
from multiprocessing import Pool, cpu_count
from functools import partial
from tqdm import tqdm

# 配置日志
def setup_logging(output_dir):
    """设置日志配置"""
    log_file = os.path.join(output_dir, f'pixel_count_log_{datetime.now().strftime("%Y%m%d_%H%M%S")}.log')
    logging.basicConfig(
        level=logging.INFO,
        format='%(asctime)s - %(levelname)s - %(message)s',
        handlers=[
            logging.FileHandler(log_file, encoding='utf-8'),
            logging.StreamHandler()
        ]
    )
    return log_file

def count_pixels_chunked(tif_file, chunk_size=512):
    """
    分块读取TIFF文件并统计像素值为1的个数
    
    参数:
        tif_file: TIFF文件路径
        chunk_size: 分块大小（像素）
    
    返回:
        像素值为1的总个数
    """
    import gc  # 导入垃圾回收模块
    
    try:
        # 打开数据集
        dataset = gdal.Open(tif_file, gdal.GA_ReadOnly)
        if dataset is None:
            logging.error(f"无法打开文件: {tif_file}")
            return 0
        
        # 获取数据集信息
        band = dataset.GetRasterBand(1)
        width = dataset.RasterXSize
        height = dataset.RasterYSize
        
        logging.info(f"处理文件: {os.path.basename(tif_file)} (尺寸: {width}x{height})")
        
        total_count = 0
        total_blocks = ((height + chunk_size - 1) // chunk_size) * ((width + chunk_size - 1) // chunk_size)
        processed_blocks = 0
        
        # 分块读取数据
        for y in tqdm(range(0, height, chunk_size)):
            # 计算当前块的高度
            current_height = min(chunk_size, height - y)
            
            for x in range(0, width, chunk_size):
                # 计算当前块的宽度
                current_width = min(chunk_size, width - x)
                
                try:
                    # 读取当前块的数据
                    data = band.ReadAsArray(x, y, current_width, current_height)
                    
                    if data is not None:
                        # 统计像素值为1的个数（由于只有0和1，可以直接求和）
                        # 使用更节省内存的方法
                        count = int(np.sum(data == 1))
                        total_count += count
                        
                        # 立即删除数据以释放内存
                        del data
                    
                    processed_blocks += 1
                    
                    # 每处理10个块进行一次垃圾回收
                    if processed_blocks % 10 == 0:
                        gc.collect()
                    
                    # 打印进度（每10%打印一次）
                    progress = (processed_blocks / total_blocks) * 100
                    if processed_blocks % max(1, total_blocks // 10) == 0:
                        logging.info(f"  进度: {progress:.1f}% ({processed_blocks}/{total_blocks} 块)")
                        
                except MemoryError as me:
                    logging.warning(f"内存不足，跳过块 ({x}, {y}): {str(me)}")
                    continue
                except Exception as block_error:
                    logging.warning(f"处理块 ({x}, {y}) 时出错: {str(block_error)}")
                    continue
        
        # 关闭数据集
        dataset = None
        
        # 强制垃圾回收
        gc.collect()
        
        logging.info(f"文件 {os.path.basename(tif_file)} 处理完成，像素值为1的个数: {total_count}")
        return total_count
        
    except Exception as e:
        logging.error(f"处理文件 {tif_file} 时出错: {str(e)}")
        return 0

def extract_year_from_filename(filename):
    """
    从文件名中提取年份
    
    参数:
        filename: 文件名
    
    返回:
        年份（整数），如果提取失败返回None
    """
    # 使用正则表达式提取年份
    match = re.search(r'(\d{4})', filename)
    if match:
        return int(match.group(1))
    return None

def process_single_file(args):
    """
    处理单个文件的包装函数（用于多进程）
    
    参数:
        args: 包含文件路径和其他参数的元组
    
    返回:
        包含年份、文件名、像素个数的字典
    """
    tif_file, chunk_size = args
    
    # 提取年份
    filename = os.path.basename(tif_file)
    year = extract_year_from_filename(filename)
    
    if year is None:
        logging.warning(f"无法从文件名 {filename} 中提取年份")
        return None
    
    # 统计像素个数
    pixel_count = count_pixels_chunked(tif_file, chunk_size)
    
    return {
        'year': year,
        'filename': filename,
        'pixel_count': pixel_count
    }

def main():
    """
    主函数
    """
    # 设置路径
    data_dir = r"F:\BaiduSyncdisk\论文\非洲城市发展和驱动力分析\数据\GISA_不透水面\逐年GISA_裁剪非洲"
    output_dir = r"F:\BaiduSyncdisk\论文\非洲城市发展和驱动力分析\数据\处理结果\GASA_新的统计_2025.07.16\非洲不透水面像素统计"
    
    # 设置日志
    log_file = setup_logging(output_dir)
    logging.info(f"开始处理GISA不透水面数据统计")
    logging.info(f"数据目录: {data_dir}")
    logging.info(f"输出目录: {output_dir}")
    logging.info(f"日志文件: {log_file}")
    
    # 像素大小（米）
    pixel_size_x = 30.0871513781417228
    pixel_size_y = 29.3783790446617985
    pixel_area_m2 = pixel_size_x * pixel_size_y  # 平方米
    pixel_area_km2 = pixel_area_m2 / 1000000  # 平方公里
    
    logging.info(f"像素大小: {pixel_size_x:.6f} x {pixel_size_y:.6f} 米")
    logging.info(f"单个像素面积: {pixel_area_m2:.6f} 平方米 ({pixel_area_km2:.9f} 平方公里)")
    
    # 查找所有TIFF文件
    tif_pattern = os.path.join(data_dir, "GISA_Africa_*_binary.tif")
    tif_files = glob.glob(tif_pattern)
    
    if not tif_files:
        logging.error(f"在目录 {data_dir} 中未找到匹配的TIFF文件")
        return
    
    logging.info(f"找到 {len(tif_files)} 个TIFF文件")
    
    # 设置分块大小和进程数（减小以节省内存）
    chunk_size = 2560  # 减小分块大小以节省内存
    num_processes = min(10, len(tif_files))  # 限制进程数以减少内存压力
    
    logging.info(f"使用 {num_processes} 个进程进行并行处理")
    logging.info(f"分块大小: {chunk_size}x{chunk_size} 像素")
    logging.info(f"内存优化模式：使用较小的分块和较少的进程数")
    
    # 准备参数
    args_list = [(tif_file, chunk_size) for tif_file in tif_files]
    
    # 使用多进程处理文件
    results = []
    
    if num_processes > 1:
        logging.info("开始多进程处理...")
        with Pool(processes=num_processes) as pool:
            results = pool.map(process_single_file, args_list)
    else:
        logging.info("开始单进程处理...")
        for args in args_list:
            result = process_single_file(args)
            results.append(result)
    
    # 过滤掉None结果
    results = [r for r in results if r is not None]
    
    if not results:
        logging.error("没有成功处理任何文件")
        return
    
    # 创建DataFrame
    df = pd.DataFrame(results)
    
    # 计算面积
    df['area_m2'] = df['pixel_count'] * pixel_area_m2
    df['area_km2'] = df['pixel_count'] * pixel_area_km2
    
    # 按年份排序
    df = df.sort_values('year')
    
    # 重置索引
    df = df.reset_index(drop=True)
    
    # 添加统计信息
    df['pixel_size_x_m'] = pixel_size_x
    df['pixel_size_y_m'] = pixel_size_y
    df['pixel_area_m2'] = pixel_area_m2
    df['pixel_area_km2'] = pixel_area_km2
    
    # 输出文件路径
    output_file = os.path.join(output_dir, f'非洲不透水面像素统计_{datetime.now().strftime("%Y%m%d_%H%M%S")}.csv')
    
    # 保存结果
    df.to_csv(output_file, index=False, encoding='utf-8-sig')
    
    logging.info(f"结果已保存到: {output_file}")
    
    # 打印统计摘要
    logging.info("\n=== 统计摘要 ===")
    logging.info(f"处理年份范围: {df['year'].min()} - {df['year'].max()}")
    logging.info(f"总文件数: {len(df)}")
    logging.info(f"总像素数: {df['pixel_count'].sum():,}")
    logging.info(f"总面积: {df['area_km2'].sum():.2f} 平方公里")
    logging.info(f"平均年度面积: {df['area_km2'].mean():.2f} 平方公里")
    
    # 显示前几行结果
    logging.info("\n=== 前10年数据预览 ===")
    preview_df = df[['year', 'pixel_count', 'area_km2']].head(10)
    for _, row in preview_df.iterrows():
        logging.info(f"{row['year']}: {row['pixel_count']:,} 像素, {row['area_km2']:.2f} km²")
    
    logging.info("处理完成！")

if __name__ == "__main__":
    main()