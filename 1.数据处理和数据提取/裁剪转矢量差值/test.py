# -*- coding: utf-8 -*-
"""
目的：将城市边界矢量文件栅格化为与GISA不透水面栅格相同坐标系和范围的栅格文件
功能：
1. 读取城市边界矢量文件和模板栅格文件
2. 检查并处理坐标系投影
3. 将矢量数据栅格化，使用城市ID作为像元值
4. 输出与模板栅格具有相同元数据的GeoTIFF文件
5. 使用多进程优化提升处理性能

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
from rasterio.enums import Resampling
from rasterio.warp import calculate_default_transform, reproject
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor
from multiprocessing import cpu_count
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
MAX_WORKERS = min(cpu_count(), 30)  # 最大工作进程数
CHUNK_SIZE = 6000  # 分块处理大小

print("TEST SUCESS")