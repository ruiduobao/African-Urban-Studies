#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
超高效版矢量网格栅格统计工具
目的：针对当前15秒/块的性能瓶颈进行激进优化，目标达到5秒/块以内

优化策略：
1. 使用更大的分块大小(8000要素/块)
2. 优化rasterstats参数(减少精度换取速度)
3. 使用内存映射读取栅格
4. 简化几何处理和验证
5. 减少I/O操作频率
6. 添加详细性能监控
7. 使用更高效的数据结构

作者：锐多宝 (ruiduobao)
日期：2025-07-31
"""

import os
import sys
import time
import logging
import warnings
import gc
from pathlib import Path
from datetime import datetime
from typing import List, Dict, Any, Tuple

import numpy as np
import pandas as pd
import geopandas as gpd
import rasterio
from rasterio.windows import Window
from rasterio.features import rasterize
from rasterstats import zonal_stats
from shapely.geometry import box
from tqdm import tqdm
import psutil
import pickle

# 忽略警告以提升性能
warnings.filterwarnings('ignore')
os.environ['GDAL_DISABLE_READDIR_ON_OPEN'] = 'EMPTY_DIR'
os.environ['GDAL_MAX_DATASET_POOL_SIZE'] = '1000'

class SuperFastVectorRasterStats:
    """超高效矢量栅格统计类"""
    
    def __init__(self):
        # 输入文件路径
        self.vector_path = r"F:\BaiduSyncdisk\论文\非洲城市发展和驱动力分析\制图\整体非洲不透水面格局\网格矢量\不透水面网格.shp"
        self.raster_path = r"F:\BaiduSyncdisk\论文\非洲城市发展和驱动力分析\数据\GISA_不透水面\逐年GISA_裁剪非洲\GISA_Africa_2021_binary.tif"
        
        # 输出目录
        self.output_dir = Path("输出结果")
        self.output_dir.mkdir(exist_ok=True)
        
        # 超高效配置参数
        self.chunk_size = 8000  # 更大的分块大小
        self.max_workers = min(8, psutil.cpu_count())  # 限