# -*- coding: utf-8 -*-
"""
目的：对GISA不透水面数据进行两年一次的差值处理
功能：计算指定时间间隔内不透水面的变化量，并保存为TIF文件
作者：锐多宝 (ruiduobao)
日期：2025-07-19
更新：适配新环境，解决PROJ数据库问题
"""

import os
import sys
import warnings
from pathlib import Path
import logging
from datetime import datetime
import multiprocessing as mp
from functools import partial

# 首先设置正确的PROJ_LIB环境变量（在导入rasterio之前）
conda_env_path = Path(sys.executable).parent
proj_lib_path = conda_env_path / "Library" / "share" / "proj"
if proj_lib_path.exists():
    os.environ['PROJ_LIB'] = str(proj_lib_path)
    print(f"✓ 设置PROJ_LIB为: {proj_lib_path}")
else:
    print(f"✗ PROJ库路径不存在: {proj_lib_path}")

# 过滤PROJ相关警告
warnings.filterwarnings('ignore', category=UserWarning, module='rasterio')
warnings.filterwarnings('ignore', message='.*PROJ.*')
warnings.filterwarnings('ignore', message='.*proj_create_from_database.*')
warnings.filterwarnings('ignore', message='.*Cannot find proj.db.*')

try:
    import numpy as np
    import rasterio
    from rasterio.windows import Window
    from tqdm import tqdm
    print("✓ 所有必要库导入成功")
except ImportError as e:
    print(f"✗ 库导入失败: {e}")
    print("请确保已安装所有必要的库：conda install -c conda-forge gdal rasterio numpy tqdm")
    sys.exit(1)

# 配置参数
INPUT_DIR = Path(r"F:\BaiduSyncdisk\论文\非洲城市发展和驱动力分析\数据\GISA_不透水面\逐年GISA_裁剪非洲")
OUTPUT_DIR = Path(r"F:\BaiduSyncdisk\论文\非洲城市发展和驱动力分析\数据\GISA_不透水面\差值处理结果_两年一次")
LOG_DIR = OUTPUT_DIR / "logs"

# 时间间隔配置：从1985年到2021年，每两年一次
# 格式：(结束年, 开始年)
TIME_INTERVALS = [
    (1987, 1985), (1989, 1987), (1991, 1989), (1993, 1991), (1995, 1993),
    (1997, 1995), (1999, 1997), (2001, 1999), (2003, 2001), (2005, 2003),
    (2007, 2005), (2009, 2007), (2011, 2009), (2013, 2011), (2015, 2013),
    (2017, 2015), (2019, 2017), (2021, 2019)
]

# 处理参数
CHUNK_SIZE = 2048  # 分块处理大小
NUM_PROCESSES = min(4, mp.cpu_count())  # 使用的进程数

def setup_logging():
    """
    设置日志记录
    """
    LOG_DIR.mkdir(parents=True, exist_ok=True)
    
    log_filename = LOG_DIR / f"gisa_difference_processing_{datetime.now().strftime('%Y%m%d_%H%M%S')}.log"
    
    logging.basicConfig(
        level=logging.INFO,
        format='%(asctime)s - %(levelname)s - %(message)s',
        handlers=[
            logging.FileHandler(log_filename, encoding='utf-8'),
            logging.StreamHandler(sys.stdout)
        ]
    )
    
    return logging.getLogger(__name__)

def find_gisa_file(year, input_dir):
    """
    查找指定年份的GISA文件
    
    Args:
        year (int): 年份
        input_dir (Path): 输入目录
    
    Returns:
        Path or None: 找到的文件路径，如果未找到则返回None
    """
    patterns = [
        f"GISA_Africa_{year}_binary.tif",
        f"GISA_Africa_{year}.tif",
        f"*{year}*.tif"
    ]
    
    for pattern in patterns:
        files = list(input_dir.glob(pattern))
        if files:
            return files[0]
    
    return None

def process_chunk(args):
    """
    处理单个数据块
    
    Args:
        args: 包含处理参数的元组
    
    Returns:
        tuple: (row_start, col_start, chunk_data)
    """
    row_start, col_start, chunk_size, file1_path, file2_path = args
    
    try:
        with rasterio.open(file1_path) as src1, rasterio.open(file2_path) as src2:
            # 定义读取窗口
            window = Window(col_start, row_start, 
                          min(chunk_size, src1.width - col_start),
                          min(chunk_size, src1.height - row_start))
            
            # 读取数据块
            data1 = src1.read(1, window=window).astype(np.float32)
            data2 = src2.read(1, window=window).astype(np.float32)
            
            # 计算差值
            diff_data = data2 - data1
            
            return (row_start, col_start, diff_data)
    
    except Exception as e:
        logging.error(f"处理数据块 ({row_start}, {col_start}) 时出错: {e}")
        return None

def process_time_interval(start_year, end_year, input_dir, output_dir, logger):
    """
    处理单个时间间隔的差值计算
    
    Args:
        start_year (int): 开始年份
        end_year (int): 结束年份
        input_dir (Path): 输入目录
        output_dir (Path): 输出目录
        logger: 日志记录器
    
    Returns:
        bool: 处理是否成功
    """
    logger.info(f"开始处理时间间隔: {start_year} -> {end_year}")
    
    # 查找输入文件
    file1_path = find_gisa_file(start_year, input_dir)
    file2_path = find_gisa_file(end_year, input_dir)
    
    if not file1_path:
        logger.error(f"未找到{start_year}年的GISA文件")
        return False
    
    if not file2_path:
        logger.error(f"未找到{end_year}年的GISA文件")
        return False
    
    logger.info(f"  输入文件1: {file1_path.name}")
    logger.info(f"  输入文件2: {file2_path.name}")
    
    # 定义输出文件
    output_filename = f"GISA_Africa_difference_{start_year}_to_{end_year}.tif"
    output_path = output_dir / output_filename
    
    try:
        # 读取第一个文件的元数据
        with rasterio.open(file1_path) as src:
            profile = src.profile.copy()
            width, height = src.width, src.height
            
            # 确保CRS信息正确保存
            if src.crs:
                profile['crs'] = src.crs
                logger.info(f"  保留坐标系: {src.crs}")
            
            # 更新输出配置
            profile.update({
                'dtype': 'float32',
                'compress': 'lzw',
                'tiled': True,
                'blockxsize': 512,
                'blockysize': 512
            })
        
        # 创建输出文件
        with rasterio.open(output_path, 'w', **profile) as dst:
            # 生成处理块的参数
            chunk_args = []
            for row_start in range(0, height, CHUNK_SIZE):
                for col_start in range(0, width, CHUNK_SIZE):
                    chunk_args.append((row_start, col_start, CHUNK_SIZE, file1_path, file2_path))
            
            logger.info(f"  总共需要处理 {len(chunk_args)} 个数据块")
            
            # 使用多进程处理数据块
            with mp.Pool(processes=NUM_PROCESSES) as pool:
                results = list(tqdm(
                    pool.imap(process_chunk, chunk_args),
                    total=len(chunk_args),
                    desc=f"处理 {start_year}->{end_year}"
                ))
            
            # 写入结果
            for result in results:
                if result is not None:
                    row_start, col_start, chunk_data = result
                    window = Window(col_start, row_start, chunk_data.shape[1], chunk_data.shape[0])
                    dst.write(chunk_data, 1, window=window)
        
        logger.info(f"  ✓ 成功保存差值文件: {output_path.name}")
        
        # 验证输出文件
        with rasterio.open(output_path) as dst:
            sample_data = dst.read(1, window=Window(0, 0, 100, 100))
            logger.info(f"  文件验证 - 数据范围: {sample_data.min():.3f} 到 {sample_data.max():.3f}")
            logger.info(f"  文件验证 - 坐标系: {dst.crs}")
        
        return True
        
    except Exception as e:
        logger.error(f"处理时间间隔 {start_year}->{end_year} 时出错: {e}")
        return False

def main():
    """
    主处理函数
    """
    # 设置日志
    logger = setup_logging()
    
    logger.info("=" * 60)
    logger.info("GISA不透水面数据差值处理 - 两年一次间隔")
    logger.info("=" * 60)
    logger.info(f"Python版本: {sys.version}")
    logger.info(f"rasterio版本: {rasterio.__version__}")
    logger.info(f"PROJ_LIB环境变量: {os.environ.get('PROJ_LIB', '未设置')}")
    
    # 检查输入目录
    if not INPUT_DIR.exists():
        logger.error(f"输入目录不存在: {INPUT_DIR}")
        return
    
    # 创建输出目录
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    logger.info(f"输入目录: {INPUT_DIR}")
    logger.info(f"输出目录: {OUTPUT_DIR}")
    
    # 显示处理配置
    logger.info(f"时间间隔数量: {len(TIME_INTERVALS)}")
    logger.info(f"数据块大小: {CHUNK_SIZE}")
    logger.info(f"并行进程数: {NUM_PROCESSES}")
    
    # 处理每个时间间隔
    successful_count = 0
    failed_intervals = []
    
    for i, (end_year, start_year) in enumerate(TIME_INTERVALS, 1):
        logger.info(f"\n[{i}/{len(TIME_INTERVALS)}] 处理时间间隔: {start_year} -> {end_year}")
        
        success = process_time_interval(start_year, end_year, INPUT_DIR, OUTPUT_DIR, logger)
        
        if success:
            successful_count += 1
        else:
            failed_intervals.append((start_year, end_year))
    
    # 输出处理总结
    logger.info("\n" + "=" * 60)
    logger.info("处理完成总结")
    logger.info("=" * 60)
    logger.info(f"成功处理: {successful_count}/{len(TIME_INTERVALS)} 个时间间隔")
    
    if failed_intervals:
        logger.warning("失败的时间间隔:")
        for start_year, end_year in failed_intervals:
            logger.warning(f"  {start_year} -> {end_year}")
    else:
        logger.info("🎉 所有时间间隔处理成功！")
    
    logger.info(f"输出文件保存在: {OUTPUT_DIR}")
    logger.info(f"日志文件保存在: {LOG_DIR}")

if __name__ == "__main__":
    main()