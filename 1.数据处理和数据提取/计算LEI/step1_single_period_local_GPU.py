# -*- coding: utf-8 -*-
"""
目的：计算单个时间段的景观扩张指数（Landscape Expansion Index, LEI）
功能：
1. 专门处理单个时间段的LEI计算，用于并行化处理
2. 接收命令行参数指定处理的时间段
3. 使用分块处理策略，避免内存溢出问题
4. 输出单个时间段的CSV统计结果

💡 并行化优化：每个时间段独立运行，可在不同超算节点上并行处理

作者：锐多宝 (ruiduobao)
日期：2025-07-16
"""

import os
import sys
import time
import logging
import argparse
from pathlib import Path
from datetime import datetime
import numpy as np
import pandas as pd
import rasterio
from tqdm import tqdm
import warnings
import gc
import psutil
from concurrent.futures import ProcessPoolExecutor, as_completed
from multiprocessing import cpu_count

# 🚀 GPU加速库导入
try:
    import cupy as cp
    from cupyx.scipy import ndimage as cp_ndi
    from cupyx.scipy.ndimage import center_of_mass as cp_center_of_mass
    GPU_AVAILABLE = True
    print("🚀 GPU加速已启用 - 使用CuPy")
    # 获取GPU信息
    gpu_info = cp.cuda.runtime.getDeviceProperties(0)
    gpu_memory = cp.cuda.runtime.memGetInfo()
    print(f"GPU设备: {gpu_info['name'].decode()}")
    print(f"GPU内存: {gpu_memory[1] / (1024**3):.1f} GB 总计, {gpu_memory[0] / (1024**3):.1f} GB 可用")
except ImportError:
    import cupy as cp
    # 如果没有CuPy，使用NumPy作为fallback
    cp = np
    from scipy import ndimage as cp_ndi
    from scipy.ndimage import center_of_mass as cp_center_of_mass
    GPU_AVAILABLE = False
    print("⚠️ GPU加速不可用 - 使用CPU模式")

# 传统CPU库（作为备用）
from scipy import ndimage as ndi
warnings.filterwarnings('ignore')

# ==================== 配置参数 ====================

# 输入文件路径配置
CITY_ID_RASTER = Path(r"F:\BaiduSyncdisk\论文\非洲城市发展和驱动力分析\数据\处理结果\GASA_新的统计_2025.07.16\城市矢量数据\city_id_raster.tif")
URBAN_DATA_DIR = Path(r"F:\BaiduSyncdisk\论文\非洲城市发展和驱动力分析\数据\GISA_不透水面\逐年GISA_裁剪非洲")
GROWTH_DATA_DIR = Path(r"F:\BaiduSyncdisk\论文\非洲城市发展和驱动力分析\数据\GISA_不透水面\GISA栅格差值数据_每两年一次")

# 输出文件路径配置
OUTPUT_DIR = Path(r"F:\BaiduSyncdisk\论文\非洲城市发展和驱动力分析\数据\处理结果\GASA_新的统计_2025.07.16\LEI分析结果_两年一次")
LOG_DIR = OUTPUT_DIR / "logs"
# 时间段配置（本地版本）
TIME_PERIODS = [
    "1987 1985",
    "1989 1987",
    "1991 1989",
    "1993 1991",
    "1995 1993",
    "1997 1995",
    "1999 1997",
    "2001 1999",
    "2003 2001",
    "2005 2003",
    "2007 2005",
    "2009 2007",
    "2011 2009",
    "2013 2011",
    "2015 2013",
    "2017 2015",
    "2019 2017",
    "2021 2019"
]
# 处理参数配置
NODATA_VALUE = -99  # 城市ID栅格的NoData值
PIXEL_SIZE = 30  # 像素大小（米）
PIXEL_AREA_SQM = 30.087 * 29.37837  # 每个像素的面积（平方米）

# 🚀 GPU加速内存和并行处理配置
if GPU_AVAILABLE:
    # GPU模式配置
    gpu_memory_info = cp.cuda.runtime.memGetInfo()
    gpu_total_gb = gpu_memory_info[1] / (1024 ** 3)
    gpu_available_gb = gpu_memory_info[0] / (1024 ** 3)
    
    # GPU内存策略：使用60%的GPU内存
    CHUNK_SIZE = int(gpu_available_gb * 0.6 * (1024 ** 2) / (30 * 30 * 4))  # GPU可以处理更大的块
    CHUNK_SIZE = max(10000, min(CHUNK_SIZE, 50000))  # GPU设置更大的上下限
    print(f'🚀 GPU模式动态计算 CHUNK_SIZE: {CHUNK_SIZE}')
    
    # GPU模式下减少多进程，因为GPU本身就是并行的
    MAX_WORKERS = 1  # GPU模式使用单进程，避免GPU资源竞争
    BATCH_SIZE = 50  # GPU可以处理更大的批次
    MEMORY_THRESHOLD_GB = gpu_available_gb * 0.8  # GPU内存阈值
    estimated_memory_per_process = 2  # GPU模式每个进程预估使用2GB内存（GPU内存另算）
    available_memory_gb = psutil.virtual_memory().available / (1024 ** 3)  # CPU可用内存
    
    print(f'🚀 GPU模式配置: 单进程GPU并行, GPU内存: {gpu_available_gb:.1f}GB 可用')
    print(f'🚀 GPU内存安全策略: 使用60%GPU内存，预估需求: {CHUNK_SIZE * 30 * 30 * 4 / (1024**3):.1f}GB')
    print(f'🚀 CPU可用内存: {available_memory_gb:.1f}GB')
else:
    # CPU模式配置（原有逻辑）
    total_memory_gb = psutil.virtual_memory().total / (1024 ** 3)
    CHUNK_SIZE = int(total_memory_gb * 0.3 * (1024 ** 2) / (30 * 30 * 4))  # 本地电脑使用30%内存利用率
    CHUNK_SIZE = max(5000, min(CHUNK_SIZE, 20000))  # 本地电脑设置更小的上下限
    print(f'CPU模式动态计算 CHUNK_SIZE: {CHUNK_SIZE}')
    BATCH_SIZE = 10  # 本地电脑减小批处理大小
    
    # 🚀 本地电脑内存优化：更保守的进程数配置
    available_memory_gb = psutil.virtual_memory().available / (1024 ** 3)
    estimated_memory_per_process = 4  # 本地电脑每个进程预估使用4GB内存
    # 🔧 本地电脑保守策略：使用30%可用内存，并限制最大进程数为2
    max_workers_by_memory = max(1, int(available_memory_gb * 0.3 / estimated_memory_per_process))  # 使用30%可用内存
    MAX_WORKERS = min(cpu_count() - 2, max_workers_by_memory, 2)  # 本地电脑限制最大进程数为2
    print(f'CPU模式动态计算 MAX_WORKERS: {MAX_WORKERS} (可用内存: {available_memory_gb:.1f}GB, CPU核心: {cpu_count()})')
    print(f'CPU模式内存安全策略: 使用30%可用内存，最大2进程，预估总需求: {MAX_WORKERS * estimated_memory_per_process:.1f}GB')
    MEMORY_THRESHOLD_GB = 16  # 本地电脑内存使用阈值（GB）
OVERLAP_SIZE = 3  # 重叠区域大小（像素），用于解决分块边界效应
# 🚀 性能优化配置：增大块大小和批处理大小，减少I/O开销和进程间通信成本
# 💡 坐标系统说明：GISA栅格差值数据和CITY_ID_RASTER具有完全一致的坐标系统和行列号，
# 因此重叠区域处理时可以直接使用扩展窗口的起始坐标作为偏移量，无需复杂的坐标转换

# ==================== 日志配置 ====================

def setup_logging(period_str):
    """
    设置日志记录系统
    
    参数:
        period_str (str): 时间段字符串，用于日志文件命名
    
    返回:
        str: 日志文件路径
    """
    # 创建日志目录
    LOG_DIR.mkdir(parents=True, exist_ok=True)
    
    # 设置日志文件名（包含时间戳和时间段）
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    log_file = LOG_DIR / f"lei_analysis_{period_str}_{timestamp}.log"
    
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

# ==================== GPU内存管理函数 ====================

def get_gpu_memory_usage():
    """
    获取GPU内存使用情况
    
    返回:
        tuple: (已使用内存GB, 总内存GB)
    """
    if GPU_AVAILABLE:
        gpu_memory = cp.cuda.runtime.memGetInfo()
        used_gb = (gpu_memory[1] - gpu_memory[0]) / (1024**3)
        total_gb = gpu_memory[1] / (1024**3)
        return used_gb, total_gb
    else:
        return 0, 0

def clear_gpu_cache():
    """
    清理GPU内存缓存
    """
    if GPU_AVAILABLE:
        cp.get_default_memory_pool().free_all_blocks()
        cp.get_default_pinned_memory_pool().free_all_blocks()
        logging.info("🚀 GPU内存缓存已清理")

def to_gpu(array):
    """
    将NumPy数组转换为GPU数组
    
    参数:
        array (np.ndarray): 输入数组
    
    返回:
        cp.ndarray or np.ndarray: GPU数组（如果可用）或原数组
    """
    if GPU_AVAILABLE and isinstance(array, np.ndarray):
        return cp.asarray(array)
    return array

def to_cpu(array):
    """
    将GPU数组转换为NumPy数组
    
    参数:
        array: 输入数组
    
    返回:
        np.ndarray: NumPy数组
    """
    if GPU_AVAILABLE and hasattr(array, 'get'):
        return array.get()
    return array

# ==================== 核心处理函数 ====================

def get_memory_usage():
    """
    获取当前内存使用情况
    
    返回:
        float: 内存使用量（GB）
    """
    process = psutil.Process()
    memory_info = process.memory_info()
    cpu_memory = memory_info.rss / (1024**3)  # 转换为GB
    
    if GPU_AVAILABLE:
        gpu_used, gpu_total = get_gpu_memory_usage()
        logging.info(f"内存使用: CPU {cpu_memory:.1f}GB, GPU {gpu_used:.1f}/{gpu_total:.1f}GB")
        return cpu_memory + gpu_used
    else:
        return cpu_memory

def prefilter_empty_chunks(growth_file, height, width):
    """
    🚀 GPU加速：预过滤空块，避免处理没有增长数据的块
    
    参数:
        growth_file (Path): 增长数据文件路径
        height (int): 栅格高度
        width (int): 栅格宽度
    
    返回:
        set: 包含增长数据的块索引集合 (y_idx, x_idx)
    """
    logging.info("🚀 GPU加速预过滤空块以提升性能...")
    
    num_chunks_y = (height + CHUNK_SIZE - 1) // CHUNK_SIZE
    num_chunks_x = (width + CHUNK_SIZE - 1) // CHUNK_SIZE
    
    valid_chunks = set()
    
    with rasterio.open(growth_file) as src:
        for y_idx in range(num_chunks_y):
            for x_idx in range(num_chunks_x):
                # 计算当前块的范围
                y_start = y_idx * CHUNK_SIZE
                x_start = x_idx * CHUNK_SIZE
                y_end = min(y_start + CHUNK_SIZE, height)
                x_end = min(x_start + CHUNK_SIZE, width)
                
                # 创建窗口并快速检查
                from rasterio.windows import Window
                window = Window(x_start, y_start, x_end - x_start, y_end - y_start)
                
                try:
                    chunk_data = src.read(1, window=window)
                    # 🚀 GPU加速求和
                    if GPU_AVAILABLE:
                        chunk_gpu = to_gpu(chunk_data)
                        chunk_sum = float(cp.sum(chunk_gpu))
                    else:
                        chunk_sum = np.sum(chunk_data)
                    
                    if chunk_sum > 0:
                        valid_chunks.add((y_idx, x_idx))
                except Exception:
                    continue  # 跳过有问题的块
    
    total_chunks = num_chunks_y * num_chunks_x
    valid_count = len(valid_chunks)
    logging.info(f"  有效块: {valid_count}/{total_chunks} ({valid_count/total_chunks*100:.1f}%)")
    logging.info(f"  跳过空块: {total_chunks - valid_count} 个")
    
    return valid_chunks

def check_memory_threshold():
    """
    检查内存使用是否超过阈值
    
    返回:
        bool: 是否需要进行垃圾回收
    """
    current_memory = get_memory_usage()
    if current_memory > MEMORY_THRESHOLD_GB:
        logging.warning(f"内存使用过高: {current_memory:.1f} GB，进行垃圾回收")
        return True
    return False

def get_raster_info():
    """
    获取栅格基本信息（不加载数据到内存）
    
    返回:
        dict: 栅格信息字典
    """
    logging.info("获取城市ID栅格信息...")
    
    if not CITY_ID_RASTER.exists():
        raise FileNotFoundError(f"城市ID栅格文件不存在: {CITY_ID_RASTER}")
    
    with rasterio.open(CITY_ID_RASTER) as src:
        raster_info = {
            'profile': src.profile.copy(),
            'width': src.width,
            'height': src.height,
            'crs': src.crs,
            'transform': src.transform,
            'nodata': src.nodata
        }
        
        logging.info(f"城市ID栅格信息:")
        logging.info(f"  尺寸: {src.width} x {src.height}")
        logging.info(f"  数据类型: {src.dtypes[0]}")
        logging.info(f"  NoData值: {src.nodata}")
        
        # 计算内存需求
        memory_gb = (src.width * src.height * 2) / (1024**3)  # int16 = 2 bytes
        logging.info(f"  完整加载需要内存: {memory_gb:.1f} GB")
        
        # 计算优化后的分块信息
        num_chunks_y = (src.height + CHUNK_SIZE - 1) // CHUNK_SIZE
        num_chunks_x = (src.width + CHUNK_SIZE - 1) // CHUNK_SIZE
        chunk_memory_gb = (CHUNK_SIZE * CHUNK_SIZE * 2 * 3) / (1024**3)  # 3个数组
        logging.info(f"  分块策略: {num_chunks_y}x{num_chunks_x} = {num_chunks_y * num_chunks_x} 块")
        logging.info(f"  每块内存需求: {chunk_memory_gb:.2f} GB")
    
    return raster_info

def load_raster_chunk(file_path, window, description="栅格"):
    """
    加载栅格数据块
    
    参数:
        file_path (Path): 文件路径
        window: rasterio窗口对象
        description (str): 数据描述
    
    返回:
        np.ndarray: 栅格数组块
    """
    if not file_path.exists():
        raise FileNotFoundError(f"{description}文件不存在: {file_path}")
    
    with rasterio.open(file_path) as src:
        array_chunk = src.read(1, window=window)
        
    return array_chunk

def load_raster_chunk_with_overlap(file_path, core_window, overlap_size, raster_height, raster_width, description="栅格"):
    """
    加载带重叠区域的栅格数据块
    
    参数:
        file_path (Path): 文件路径
        core_window: 核心窗口（不含重叠区域）
        overlap_size (int): 重叠区域大小（像素）
        raster_height (int): 栅格总高度
        raster_width (int): 栅格总宽度
        description (str): 数据描述
    
    返回:
        tuple: (扩展后的数组, 核心区域在扩展数组中的切片索引)
    """
    if not file_path.exists():
        raise FileNotFoundError(f"{description}文件不存在: {file_path}")
    
    from rasterio.windows import Window
    
    # 计算扩展窗口（包含重叠区域）
    x_start_ext = max(0, core_window.col_off - overlap_size)
    y_start_ext = max(0, core_window.row_off - overlap_size)
    x_end_ext = min(raster_width, core_window.col_off + core_window.width + overlap_size)
    y_end_ext = min(raster_height, core_window.row_off + core_window.height + overlap_size)
    
    # 创建扩展窗口
    extended_window = Window(
        x_start_ext, y_start_ext,
        x_end_ext - x_start_ext, y_end_ext - y_start_ext
    )
    
    # 加载扩展数据
    with rasterio.open(file_path) as src:
        extended_array = src.read(1, window=extended_window)
    
    # 计算核心区域在扩展数组中的位置
    core_x_start = core_window.col_off - x_start_ext
    core_y_start = core_window.row_off - y_start_ext
    core_x_end = core_x_start + core_window.width
    core_y_end = core_y_start + core_window.height
    
    core_slice = (slice(core_y_start, core_y_end), slice(core_x_start, core_x_end))
    
    return extended_array, core_slice

def create_buffer_zone(growth_array):
    """
    🚀 GPU加速：创建新增斑块的缓冲区
    
    参数:
        growth_array: 城市增长数组（二值）
    
    返回:
        缓冲区数组（二值）
    """
    logging.info("🚀 GPU加速创建缓冲区...")
    
    # 🚀 GPU加速膨胀操作
    if GPU_AVAILABLE:
        growth_gpu = to_gpu(growth_array)
        # 对增长区域进行膨胀操作（3x3结构元素）
        structure = cp_ndi.generate_binary_structure(2, 2)  # 8连通（包含对角线邻接）
        dilated_patches = cp_ndi.binary_dilation(growth_gpu, structure=structure)
        
        # 缓冲区 = 膨胀区域 - 原始增长区域
        buffer_zone = dilated_patches & ~growth_gpu
        
        buffer_pixels = int(cp.sum(buffer_zone))
        logging.info(f"  🚀 GPU缓冲区像素数: {buffer_pixels:,}")
        
        return buffer_zone
    else:
        # CPU fallback
        structure = ndi.generate_binary_structure(2, 2)  # 8连通（包含对角线邻接）
        dilated_patches = ndi.binary_dilation(growth_array, structure=structure)
        
        # 缓冲区 = 膨胀区域 - 原始增长区域
        buffer_zone = dilated_patches & ~growth_array
        
        buffer_pixels = np.sum(buffer_zone)
        logging.info(f"  CPU缓冲区像素数: {buffer_pixels:,}")
        
        return buffer_zone

def identify_growth_patches(growth_array):
    """
    🚀 GPU加速：识别城市增长斑块
    
    参数:
        growth_array: 城市增长数组（二值）
    
    返回:
        tuple: (labeled_patches, num_patches)
    """
    # 🚀 GPU加速斑块标记
    if GPU_AVAILABLE:
        growth_gpu = to_gpu(growth_array)
        # 使用8连通进行斑块标记
        structure = cp_ndi.generate_binary_structure(2, 2)  # 8连通
        labeled_patches, num_patches = cp_ndi.label(growth_gpu, structure=structure)
        
        # 只在斑块数量较多时输出日志
        if num_patches > 1000:
            logging.info(f"  🚀 GPU检测到 {num_patches} 个增长斑块")
        
        return labeled_patches, num_patches
    else:
        # CPU fallback
        structure = ndi.generate_binary_structure(2, 2)  # 8连通
        labeled_patches, num_patches = ndi.label(growth_array, structure=structure)
        
        # 只在斑块数量较多时输出日志
        if num_patches > 1000:
            logging.info(f"  CPU检测到 {num_patches} 个增长斑块")
        
        return labeled_patches, num_patches

def calculate_zonal_statistics_hybrid(labeled_patches, num_patches, city_id_array, 
                                    growth_array, buffer_zone, start_year_urban_array, 
                                    x_offset=0, y_offset=0):
    """
    🚀 GPU加速：动态分组的混合计算策略 (GPU-Accelerated Hybrid Computation with Dynamic Grouping)
    
    核心思想：智能地将斑块分为两类，并使用GPU加速计算：
    1. "独立斑块" (Isolates)：缓冲区不重叠，使用GPU快速向量化方法
    2. "集群斑块" (Clusters)：缓冲区重叠，使用GPU精确循环方法
    
    参数:
        labeled_patches: 标记的斑块数组
        num_patches (int): 斑块数量
        city_id_array: 城市ID数组
        growth_array: 增长数组
        buffer_zone: 全局缓冲区数组（未使用，保留兼容性）
        start_year_urban_array: 起始年份建成区数组
        x_offset (int): X坐标偏移量
        y_offset (int): Y坐标偏移量
    
    返回:
        dict: 统计结果字典
    """
    if GPU_AVAILABLE:
        logging.info("🚀 GPU加速计算分区统计（动态分组混合策略）...")
        return _calculate_zonal_statistics_gpu(labeled_patches, num_patches, city_id_array, 
                                             growth_array, buffer_zone, start_year_urban_array, 
                                             x_offset, y_offset)
    else:
        logging.info("CPU计算分区统计（动态分组混合策略）...")
        return _calculate_zonal_statistics_cpu(labeled_patches, num_patches, city_id_array, 
                                             growth_array, buffer_zone, start_year_urban_array, 
                                             x_offset, y_offset)

def _calculate_zonal_statistics_gpu(labeled_patches, num_patches, city_id_array, 
                                  growth_array, buffer_zone, start_year_urban_array, 
                                  x_offset=0, y_offset=0):
    """
    🚀 GPU加速版本的分区统计计算
    """
    
    # 定义CuPy版本的center_of_mass函数
    def cp_center_of_mass(input_array, labels, index):
        """CuPy版本的center_of_mass函数"""
        results = []
        for idx in index:
            mask = (labels == idx)
            if cp.any(mask):
                coords = cp.where(mask)
                weights = input_array[mask]
                if cp.sum(weights) > 0:
                    center_y = cp.sum(coords[0] * weights) / cp.sum(weights)
                    center_x = cp.sum(coords[1] * weights) / cp.sum(weights)
                    # 显式转换为Python float
                    results.append((float(center_y.get()), float(center_x.get())))
                else:
                    results.append((0.0, 0.0))
            else:
                results.append((0.0, 0.0))
        return results
    
    if num_patches == 0:
        logging.warning("没有检测到增长斑块")
        return {
            'patch_ids': np.array([]),
            'patch_city_ids': np.array([]),
            'patch_area_pixels': np.array([]),
            'Ao_pixels': np.array([]),
            'Av_pixels': np.array([]),
            'centroid_x': np.array([]),
            'centroid_y': np.array([])
        }
    
    # 🚀 GPU加速：将所有数组转移到GPU，确保数据类型一致性
    labeled_patches_gpu = to_gpu(labeled_patches.astype(np.int32))
    city_id_array_gpu = to_gpu(city_id_array.astype(np.int32))
    growth_array_gpu = to_gpu(growth_array.astype(np.bool_))
    start_year_urban_array_gpu = to_gpu(start_year_urban_array.astype(np.bool_))
    
    # 确保NODATA_VALUE在GPU上的数据类型一致
    NODATA_VALUE_GPU = cp.int32(NODATA_VALUE) if GPU_AVAILABLE else NODATA_VALUE
    
    # 🔍 调试：输出数据类型和基本统计信息
    if GPU_AVAILABLE:
        logging.info(f"  🔍 GPU数据类型: labeled_patches={labeled_patches_gpu.dtype}, city_id_array={city_id_array_gpu.dtype}")
        logging.info(f"  🔍 城市ID数组统计: 最小值={cp.min(city_id_array_gpu)}, 最大值={cp.max(city_id_array_gpu)}, 唯一值数量={cp.unique(city_id_array_gpu).size}")
        logging.info(f"  🔍 NODATA_VALUE_GPU={NODATA_VALUE_GPU}, 类型={type(NODATA_VALUE_GPU)}")
    else:
        logging.info(f"  🔍 CPU数据类型: labeled_patches={labeled_patches.dtype}, city_id_array={city_id_array.dtype}")
        logging.info(f"  🔍 城市ID数组统计: 最小值={np.min(city_id_array)}, 最大值={np.max(city_id_array)}, 唯一值数量={np.unique(city_id_array).size}")
    
    # ==================== 步骤1：GPU加速识别所有斑块及其交互关系 ====================
    
    # 创建膨胀结构元素
    structure = cp_ndi.generate_binary_structure(2, 2)  # 8连通
    
    # 🚀 GPU加速：对增长区域进行膨胀操作，识别交互"簇"
    dilated_growth_array = cp_ndi.binary_dilation(growth_array_gpu, structure=structure)
    
    # 🚀 GPU加速：对膨胀后的区域进行标记，得到"簇"ID
    cluster_id_raster, num_clusters = cp_ndi.label(dilated_growth_array, structure=structure)
    
    # ==================== 步骤2：GPU加速分离"独立斑块"与"集群斑块" ====================
    
    # 为每个原始斑块找到其所属的簇ID
    patch_to_cluster = {}
    cluster_patch_count = {}
    
    for patch_id in range(1, num_patches + 1):
        # 🚀 GPU加速：获取当前斑块的掩码
        patch_mask = (labeled_patches_gpu == patch_id)
        
        # 🚀 GPU加速：找到该斑块对应的簇ID（取众数）
        cluster_ids_in_patch = cluster_id_raster[patch_mask]
        cluster_ids_in_patch = cluster_ids_in_patch[cluster_ids_in_patch > 0]
        
        if cp.size(cluster_ids_in_patch) > 0:
            # 转换到CPU进行bincount操作（CuPy的bincount可能有限制）
            cluster_ids_cpu = to_cpu(cluster_ids_in_patch)
            cluster_id = np.bincount(cluster_ids_cpu).argmax()
            patch_to_cluster[patch_id] = cluster_id
            
            # 统计每个簇包含的斑块数量
            if cluster_id not in cluster_patch_count:
                cluster_patch_count[cluster_id] = 0
            cluster_patch_count[cluster_id] += 1
    
    # 分类斑块
    isolated_patch_ids = []
    clustered_patch_ids = []
    
    for patch_id, cluster_id in patch_to_cluster.items():
        if cluster_patch_count[cluster_id] == 1:
            isolated_patch_ids.append(patch_id)  # 独立斑块
        else:
            clustered_patch_ids.append(patch_id)  # 集群斑块
    
    logging.info(f"  斑块分类: 独立斑块 {len(isolated_patch_ids)} 个, 集群斑块 {len(clustered_patch_ids)} 个")
    logging.info(f"  性能提升: {len(isolated_patch_ids)/num_patches*100:.1f}% 斑块使用快速通道")
    
    # ==================== GPU加速基础计算（所有斑块共用） ====================
    
    # 创建斑块索引
    patch_ids = cp.arange(1, num_patches + 1) if GPU_AVAILABLE else np.arange(1, num_patches + 1)
    
    # 🚀 GPU加速：向量化计算斑块面积
    if GPU_AVAILABLE:
        patch_areas = cp.bincount(labeled_patches_gpu.ravel())[1:num_patches+1]
    else:
        patch_areas = np.bincount(labeled_patches.ravel())[1:num_patches+1]
    
    # 🚀 GPU加速：向量化计算质心坐标
    if GPU_AVAILABLE:
        y_indices, x_indices = cp.indices(labeled_patches_gpu.shape)
        ones_like_patches = cp.ones_like(labeled_patches_gpu)
        # 转换patch_ids到CPU进行质心计算
        patch_ids_cpu = to_cpu(patch_ids)
        centroids = cp_center_of_mass(ones_like_patches, labeled_patches_gpu, patch_ids_cpu)
        # 转换质心结果到CPU进行后续处理
        centroids_cpu = [to_cpu(c) if hasattr(c, 'get') else c for c in centroids]
        centroid_y = np.array([float(c[0]) for c in centroids_cpu]) + y_offset
        centroid_x = np.array([float(c[1]) for c in centroids_cpu]) + x_offset
    else:
        y_indices, x_indices = np.indices(labeled_patches.shape)
        centroids = center_of_mass(np.ones_like(labeled_patches), labeled_patches, patch_ids)
        centroid_y = np.array([c[0] for c in centroids]) + y_offset
        centroid_x = np.array([c[1] for c in centroids]) + x_offset
    
    # 初始化结果数组
    if GPU_AVAILABLE:
        Ao_pixels = cp.zeros(num_patches)
        Av_pixels = cp.zeros(num_patches)
        patch_city_ids = cp.zeros(num_patches)
    else:
        Ao_pixels = np.zeros(num_patches)
        Av_pixels = np.zeros(num_patches)
        patch_city_ids = np.zeros(num_patches)
    
    # 🚀 GPU加速：计算城市ID（向量化）
    valid_patches_count = 0
    debug_patch_samples = []
    for i, patch_id in enumerate(patch_ids):
        if GPU_AVAILABLE:
            patch_mask = (labeled_patches_gpu == patch_id)
            patch_city_ids_in_patch = city_id_array_gpu[patch_mask]
            
            # 调试：检查数据类型和值
            if i < 5:  # 只记录前5个斑块的详细信息
                patch_city_ids_cpu = to_cpu(patch_city_ids_in_patch)
                unique_ids = np.unique(patch_city_ids_cpu)
                debug_patch_samples.append(f"斑块{patch_id}: 城市ID={unique_ids[:5]}...(共{len(unique_ids)}个)")
            
            valid_city_ids = patch_city_ids_in_patch[(patch_city_ids_in_patch != NODATA_VALUE_GPU) & (patch_city_ids_in_patch > -1)]
            
            if valid_city_ids.size > 0:  # 使用.size属性而不是cp.size()函数
                # 转换到CPU进行min操作
                valid_city_ids_cpu = to_cpu(valid_city_ids)
                patch_city_ids[i] = np.min(valid_city_ids_cpu)
                valid_patches_count += 1
            else:
                patch_city_ids[i] = NODATA_VALUE_GPU
        else:
            patch_mask = (labeled_patches == patch_id)
            patch_city_ids_in_patch = city_id_array[patch_mask]
            
            # 调试：检查数据类型和值
            if i < 5:  # 只记录前5个斑块的详细信息
                unique_ids = np.unique(patch_city_ids_in_patch)
                debug_patch_samples.append(f"斑块{patch_id}: 城市ID={unique_ids[:5]}...(共{len(unique_ids)}个)")
            
            valid_city_ids = patch_city_ids_in_patch[(patch_city_ids_in_patch != NODATA_VALUE) & (patch_city_ids_in_patch > -1)]
            
            if len(valid_city_ids) > 0:
                patch_city_ids[i] = np.min(valid_city_ids)
                valid_patches_count += 1
            else:
                patch_city_ids[i] = NODATA_VALUE
    
    logging.info(f"  🔍 调试信息: 总斑块数={num_patches}, 有城市ID的斑块数={valid_patches_count}")
    for sample in debug_patch_samples:
        logging.info(f"  🔍 {sample}")
    logging.info(f"  🔍 城市ID统计: 最小值={np.min(patch_city_ids[patch_city_ids != NODATA_VALUE]) if valid_patches_count > 0 else 'N/A'}, 最大值={np.max(patch_city_ids[patch_city_ids != NODATA_VALUE]) if valid_patches_count > 0 else 'N/A'}")
    
    # ==================== 步骤3：双轨制高效计算 ====================
    
    # 🚀 GPU加速：处理"独立斑块"（快速通道）
    if isolated_patch_ids:
        logging.info(f"  🚀 快速通道处理 {len(isolated_patch_ids)} 个独立斑块...")
        
        if GPU_AVAILABLE:
            # GPU加速：创建只包含独立斑块的掩码
            isolated_patch_ids_gpu = to_gpu(np.array(isolated_patch_ids))
            isolated_mask = cp.isin(labeled_patches_gpu, isolated_patch_ids_gpu)
            
            # GPU加速：一次性创建所有独立斑块的缓冲区
            isolated_dilated = cp_ndi.binary_dilation(isolated_mask, structure=structure)
            isolated_buffer = isolated_dilated & ~isolated_mask
            
            # GPU加速：向量化计算所有独立斑块的Ao和Av
            for patch_id in isolated_patch_ids:
                i = patch_id - 1  # 转换为数组索引
                patch_mask = (labeled_patches_gpu == patch_id)
                
                # 为当前斑块创建局部缓冲区
                patch_dilated = cp_ndi.binary_dilation(patch_mask, structure=structure)
                patch_buffer = patch_dilated & ~patch_mask
                
                # 计算Ao和Av
                Ao_pixels[i] = cp.sum(patch_buffer & (start_year_urban_array_gpu == 1))
                Av_pixels[i] = cp.sum(patch_buffer & (start_year_urban_array_gpu == 0))
        else:
            # CPU版本：创建只包含独立斑块的掩码
            isolated_mask = np.isin(labeled_patches, isolated_patch_ids)
            
            # 一次性创建所有独立斑块的缓冲区
            isolated_dilated = ndi.binary_dilation(isolated_mask, structure=structure)
            isolated_buffer = isolated_dilated & ~isolated_mask
            
            # 向量化计算所有独立斑块的Ao和Av
            for patch_id in isolated_patch_ids:
                i = patch_id - 1  # 转换为数组索引
                patch_mask = (labeled_patches == patch_id)
                
                # 为当前斑块创建局部缓冲区
                patch_dilated = ndi.binary_dilation(patch_mask, structure=structure)
                patch_buffer = patch_dilated & ~patch_mask
                
                # 计算Ao和Av
                Ao_pixels[i] = np.sum(patch_buffer & (start_year_urban_array == 1))
                Av_pixels[i] = np.sum(patch_buffer & (start_year_urban_array == 0))
    
    # 🚀 GPU加速：处理"集群斑块"（精确通道）
    if clustered_patch_ids:
        logging.info(f"  🎯 精确通道处理 {len(clustered_patch_ids)} 个集群斑块...")
        
        if GPU_AVAILABLE:
            # GPU加速：逐个精确计算集群斑块
            for patch_id in clustered_patch_ids:
                i = patch_id - 1  # 转换为数组索引
                patch_mask = (labeled_patches_gpu == patch_id)
                
                # 为当前斑块创建独立的缓冲区
                patch_dilated = cp_ndi.binary_dilation(patch_mask, structure=structure)
                patch_buffer = patch_dilated & ~patch_mask
                
                # 精确计算Ao和Av
                Ao_pixels[i] = cp.sum(patch_buffer & (start_year_urban_array_gpu == 1))
                Av_pixels[i] = cp.sum(patch_buffer & (start_year_urban_array_gpu == 0))
        else:
            # CPU版本：逐个精确计算集群斑块
            for patch_id in clustered_patch_ids:
                i = patch_id - 1  # 转换为数组索引
                patch_mask = (labeled_patches == patch_id)
                
                # 为当前斑块创建独立的缓冲区
                patch_dilated = ndi.binary_dilation(patch_mask, structure=structure)
                patch_buffer = patch_dilated & ~patch_mask
                
                # 精确计算Ao和Av
                Ao_pixels[i] = np.sum(patch_buffer & (start_year_urban_array == 1))
                Av_pixels[i] = np.sum(patch_buffer & (start_year_urban_array == 0))
    
    # ==================== 步骤4：GPU加速合并结果 ====================
    
    # 🚀 GPU加速：过滤有效斑块
    if GPU_AVAILABLE:
        valid_mask = (patch_city_ids != NODATA_VALUE_GPU) & (patch_city_ids > 0)
        
        # 转换GPU数据到CPU用于返回
        patch_ids_cpu = to_cpu(patch_ids)
        patch_areas_cpu = to_cpu(patch_areas)
        Ao_pixels_cpu = to_cpu(Ao_pixels)
        Av_pixels_cpu = to_cpu(Av_pixels)
        patch_city_ids_cpu = to_cpu(patch_city_ids)
        valid_mask_cpu = to_cpu(valid_mask)
        
        # 🚀 性能优化：减少日志输出
        if num_patches <= 100:  # 只在小数据集时输出详细信息
            logging.info(f"    示例斑块1: 面积={patch_areas_cpu[0]}, Ao={Ao_pixels_cpu[0]}, Av={Av_pixels_cpu[0]}")
        
        logging.info(f"  🔍 GPU最终过滤统计:")
        logging.info(f"    - 总斑块数: {num_patches}")
        logging.info(f"    - 非NODATA斑块数: {np.sum(patch_city_ids_cpu != NODATA_VALUE)}")
        logging.info(f"    - 城市ID>0的斑块数: {np.sum(patch_city_ids_cpu > 0)}")
        logging.info(f"    - 有效斑块数: {np.sum(valid_mask_cpu)}")
        logging.info(f"    - 城市ID范围: {np.min(patch_city_ids_cpu[patch_city_ids_cpu != NODATA_VALUE])} ~ {np.max(patch_city_ids_cpu[patch_city_ids_cpu != NODATA_VALUE])}" if np.sum(patch_city_ids_cpu != NODATA_VALUE) > 0 else "    - 城市ID范围: 无有效数据")
        
        # 清理GPU内存
        clear_gpu_cache()
        
        return {
            'patch_ids': patch_ids_cpu[valid_mask_cpu],
            'patch_city_ids': patch_city_ids_cpu[valid_mask_cpu].astype(int),
            'patch_area_pixels': patch_areas_cpu[valid_mask_cpu],
            'Ao_pixels': Ao_pixels_cpu[valid_mask_cpu],
            'Av_pixels': Av_pixels_cpu[valid_mask_cpu],
            'centroid_x': centroid_x[valid_mask_cpu],
            'centroid_y': centroid_y[valid_mask_cpu]
        }
    else:
        # CPU版本：过滤有效斑块
        valid_mask = (patch_city_ids != NODATA_VALUE) & (patch_city_ids > 0)
        
        # 🚀 性能优化：减少日志输出
        if num_patches <= 100:  # 只在小数据集时输出详细信息
            logging.info(f"    示例斑块1: 面积={patch_areas[0]}, Ao={Ao_pixels[0]}, Av={Av_pixels[0]}")
        
        logging.info(f"  🔍 CPU最终过滤统计:")
        logging.info(f"    - 总斑块数: {num_patches}")
        logging.info(f"    - 非NODATA斑块数: {np.sum(patch_city_ids != NODATA_VALUE)}")
        logging.info(f"    - 城市ID>0的斑块数: {np.sum(patch_city_ids > 0)}")
        logging.info(f"    - 有效斑块数: {np.sum(valid_mask)}")
        logging.info(f"    - 城市ID范围: {np.min(patch_city_ids[patch_city_ids != NODATA_VALUE])} ~ {np.max(patch_city_ids[patch_city_ids != NODATA_VALUE])}" if np.sum(patch_city_ids != NODATA_VALUE) > 0 else "    - 城市ID范围: 无有效数据")
        
        return {
            'patch_ids': patch_ids[valid_mask],
            'patch_city_ids': patch_city_ids[valid_mask].astype(int),
            'patch_area_pixels': patch_areas[valid_mask],
            'Ao_pixels': Ao_pixels[valid_mask],
            'Av_pixels': Av_pixels[valid_mask],
            'centroid_x': centroid_x[valid_mask],
            'centroid_y': centroid_y[valid_mask]
        }

def _calculate_zonal_statistics_cpu(labeled_patches, num_patches, city_id_array, 
                                   growth_array, buffer_zone, start_year_urban_array, 
                                   x_offset=0, y_offset=0):
    """
    CPU版本的分区统计计算（与GPU版本保持一致的逻辑）
    """
    from scipy.ndimage import center_of_mass
    
    if num_patches == 0:
        logging.warning("没有检测到增长斑块")
        return {
            'patch_ids': np.array([]),
            'patch_city_ids': np.array([]),
            'patch_area_pixels': np.array([]),
            'Ao_pixels': np.array([]),
            'Av_pixels': np.array([]),
            'centroid_x': np.array([]),
            'centroid_y': np.array([])
        }
    
    # ==================== 步骤1：识别所有斑块及其交互关系 ====================
    
    # 创建膨胀结构元素
    structure = ndi.generate_binary_structure(2, 2)  # 8连通
    
    # 对增长区域进行膨胀操作，识别交互"簇"
    dilated_growth_array = ndi.binary_dilation(growth_array, structure=structure)
    
    # 对膨胀后的区域进行标记，得到"簇"ID
    cluster_id_raster, num_clusters = ndi.label(dilated_growth_array, structure=structure)
    
    # ==================== 步骤2：分离"独立斑块"与"集群斑块" ====================
    
    # 为每个原始斑块找到其所属的簇ID
    patch_to_cluster = {}
    cluster_patch_count = {}
    
    for patch_id in range(1, num_patches + 1):
        patch_mask = (labeled_patches == patch_id)
        cluster_ids_in_patch = cluster_id_raster[patch_mask]
        cluster_ids_in_patch = cluster_ids_in_patch[cluster_ids_in_patch > 0]
        
        if len(cluster_ids_in_patch) > 0:
            cluster_id = np.bincount(cluster_ids_in_patch).argmax()
            patch_to_cluster[patch_id] = cluster_id
            
            if cluster_id not in cluster_patch_count:
                cluster_patch_count[cluster_id] = 0
            cluster_patch_count[cluster_id] += 1
    
    # 分类斑块
    isolated_patch_ids = []
    clustered_patch_ids = []
    
    for patch_id, cluster_id in patch_to_cluster.items():
        if cluster_patch_count[cluster_id] == 1:
            isolated_patch_ids.append(patch_id)
        else:
            clustered_patch_ids.append(patch_id)
    
    logging.info(f"  斑块分类: 独立斑块 {len(isolated_patch_ids)} 个, 集群斑块 {len(clustered_patch_ids)} 个")
    
    # ==================== 基础计算（所有斑块共用） ====================
    
    patch_ids = np.arange(1, num_patches + 1)
    patch_areas = np.bincount(labeled_patches.ravel())[1:num_patches+1]
    
    y_indices, x_indices = np.indices(labeled_patches.shape)
    centroids = center_of_mass(np.ones_like(labeled_patches), labeled_patches, patch_ids)
    centroid_y = np.array([c[0] for c in centroids]) + y_offset
    centroid_x = np.array([c[1] for c in centroids]) + x_offset
    
    Ao_pixels = np.zeros(num_patches)
    Av_pixels = np.zeros(num_patches)
    patch_city_ids = np.zeros(num_patches)
    
    # 计算城市ID
    valid_patches_count_cpu = 0
    for i, patch_id in enumerate(patch_ids):
        patch_mask = (labeled_patches == patch_id)
        patch_city_ids_in_patch = city_id_array[patch_mask]
        valid_city_ids = patch_city_ids_in_patch[(patch_city_ids_in_patch != NODATA_VALUE) & (patch_city_ids_in_patch > -1)]
        
        if len(valid_city_ids) > 0:
            patch_city_ids[i] = np.min(valid_city_ids)
            valid_patches_count_cpu += 1
        else:
            patch_city_ids[i] = NODATA_VALUE
    
    logging.info(f"  🔍 CPU调试信息: 总斑块数={num_patches}, 有城市ID的斑块数={valid_patches_count_cpu}")
    logging.info(f"  🔍 CPU城市ID统计: 最小值={np.min(patch_city_ids[patch_city_ids != NODATA_VALUE]) if valid_patches_count_cpu > 0 else 'N/A'}, 最大值={np.max(patch_city_ids[patch_city_ids != NODATA_VALUE]) if valid_patches_count_cpu > 0 else 'N/A'}")
    
    # ==================== 步骤3：双轨制高效计算 ====================
    
    # 处理独立斑块
    for patch_id in isolated_patch_ids:
        i = patch_id - 1
        patch_mask = (labeled_patches == patch_id)
        patch_dilated = ndi.binary_dilation(patch_mask, structure=structure)
        patch_buffer = patch_dilated & ~patch_mask
        
        Ao_pixels[i] = np.sum(patch_buffer & (start_year_urban_array == 1))
        Av_pixels[i] = np.sum(patch_buffer & (start_year_urban_array == 0))
    
    # 处理集群斑块
    for patch_id in clustered_patch_ids:
        i = patch_id - 1
        patch_mask = (labeled_patches == patch_id)
        patch_dilated = ndi.binary_dilation(patch_mask, structure=structure)
        patch_buffer = patch_dilated & ~patch_mask
        
        Ao_pixels[i] = np.sum(patch_buffer & (start_year_urban_array == 1))
        Av_pixels[i] = np.sum(patch_buffer & (start_year_urban_array == 0))
    
    # ==================== 步骤4：合并结果 ====================
    
    valid_mask = (patch_city_ids != NODATA_VALUE) & (patch_city_ids > 0)
    
    return {
        'patch_ids': patch_ids[valid_mask],
        'patch_city_ids': patch_city_ids[valid_mask].astype(int),
        'patch_area_pixels': patch_areas[valid_mask],
        'Ao_pixels': Ao_pixels[valid_mask],
        'Av_pixels': Av_pixels[valid_mask],
        'centroid_x': centroid_x[valid_mask],
        'centroid_y': centroid_y[valid_mask]
    }

# 保留原函数作为备用（重命名）
def calculate_zonal_statistics_legacy(labeled_patches, num_patches, city_id_array, 
                                    growth_array, buffer_zone, start_year_urban_array, 
                                    x_offset=0, y_offset=0):
    """
    计算分区统计（原向量化优化版LEI算法，作为备用）
    """
    logging.info("计算分区统计（传统向量化方法）...")
    
    if num_patches == 0:
        logging.warning("没有检测到增长斑块")
        return {
            'patch_ids': np.array([]),
            'patch_city_ids': np.array([]),
            'patch_area_pixels': np.array([]),
            'Ao_pixels': np.array([]),
            'Av_pixels': np.array([]),
            'centroid_x': np.array([]),
            'centroid_y': np.array([])
        }
    
    from scipy.ndimage import center_of_mass
    
    # 创建斑块索引
    patch_ids = np.arange(1, num_patches + 1)
    
    # 向量化计算斑块面积
    patch_areas = np.bincount(labeled_patches.ravel())[1:num_patches+1]
    
    # 向量化计算质心坐标
    y_indices, x_indices = np.indices(labeled_patches.shape)
    centroids = center_of_mass(np.ones_like(labeled_patches), labeled_patches, patch_ids)
    centroid_y = np.array([c[0] for c in centroids]) + y_offset
    centroid_x = np.array([c[1] for c in centroids]) + x_offset
    
    # 创建膨胀结构元素
    structure = ndi.generate_binary_structure(2, 2)  # 8连通
    
    # 向量化计算Ao和Av
    Ao_pixels = np.zeros(num_patches)
    Av_pixels = np.zeros(num_patches)
    patch_city_ids = np.zeros(num_patches)
    
    # 为每个斑块计算缓冲区统计
    for i, patch_id in enumerate(patch_ids):
        # 获取当前斑块的掩码
        patch_mask = (labeled_patches == patch_id)
        
        # 为当前斑块创建局部缓冲区
        dilated_patch = ndi.binary_dilation(patch_mask, structure=structure)
        patch_buffer = dilated_patch & ~patch_mask
        
        # 计算缓冲区内的Ao和Av
        Ao_pixels[i] = np.sum(patch_buffer & (start_year_urban_array == 1))
        Av_pixels[i] = np.sum(patch_buffer & (start_year_urban_array == 0))
        
        # 获取斑块所属的城市ID
        patch_city_ids_in_patch = city_id_array[patch_mask]
        valid_city_ids = patch_city_ids_in_patch[(patch_city_ids_in_patch != NODATA_VALUE) & (patch_city_ids_in_patch > -1)]
        
        if len(valid_city_ids) > 0:
            patch_city_ids[i] = np.min(valid_city_ids)
        else:
            patch_city_ids[i] = NODATA_VALUE
    
    # 过滤有效斑块
    valid_mask = (patch_city_ids != NODATA_VALUE) & (patch_city_ids > 0)
    
    logging.info(f"  有效斑块数: {np.sum(valid_mask)} / {num_patches}")
    
    return {
        'patch_ids': patch_ids[valid_mask],
        'patch_city_ids': patch_city_ids[valid_mask].astype(int),
        'patch_area_pixels': patch_areas[valid_mask],
        'Ao_pixels': Ao_pixels[valid_mask],
        'Av_pixels': Av_pixels[valid_mask],
        'centroid_x': centroid_x[valid_mask],
        'centroid_y': centroid_y[valid_mask]
    }

# 设置默认使用混合策略
calculate_zonal_statistics = calculate_zonal_statistics_hybrid

def calculate_lei_values(stats_dict, period):
    """
    计算LEI值和增长类型
    
    参数:
        stats_dict (dict): 统计结果字典
        period (tuple): 时间段 (end_year, start_year)
    
    返回:
        pd.DataFrame: LEI分析结果
    """
    if len(stats_dict['patch_ids']) == 0:
        logging.warning(f"时间段 {period[0]}-{period[1]} 没有有效的斑块数据")
        return pd.DataFrame()
    
    logging.info("计算LEI值和增长类型...")
    
    # 创建DataFrame
    df = pd.DataFrame({
        'city_id': stats_dict['patch_city_ids'],
        'period': f"{period[0]}-{period[1]}",
        'patch_id': stats_dict['patch_ids'],
        'patch_area_pixels': stats_dict['patch_area_pixels'],
        'patch_area_sqm': stats_dict['patch_area_pixels'] * PIXEL_AREA_SQM,
        'Ao_pixels': stats_dict['Ao_pixels'],
        'Av_pixels': stats_dict['Av_pixels'],
        'centroid_x': stats_dict['centroid_x'],
        'centroid_y': stats_dict['centroid_y']
    })
    
    # 计算LEI值（向量化）
    total_buffer_pixels = df['Ao_pixels'] + df['Av_pixels']
    
    # 处理分母为0的情况（LEI = 0）
    df['lei_value'] = np.where(
        total_buffer_pixels > 0,
        100.0 * df['Ao_pixels'] / total_buffer_pixels,
        0.0
    )
    
    # 分类增长类型（向量化）
    conditions = [
        df['lei_value'] > 50,
        (df['lei_value'] > 0) & (df['lei_value'] <= 50),
        df['lei_value'] == 0
    ]
    choices = ['Infilling', 'Edge-expansion', 'Outlying']
    df['growth_type'] = np.select(conditions, choices, default='Unknown')
    
    # 统计结果
    total_patches = len(df)
    infilling_count = np.sum(df['growth_type'] == 'Infilling')
    edge_expansion_count = np.sum(df['growth_type'] == 'Edge-expansion')
    outlying_count = np.sum(df['growth_type'] == 'Outlying')
    
    logging.info(f"  LEI计算完成:")
    logging.info(f"    总斑块数: {total_patches}")
    logging.info(f"    填充式: {infilling_count} ({infilling_count/total_patches*100:.1f}%)")
    logging.info(f"    边缘扩张式: {edge_expansion_count} ({edge_expansion_count/total_patches*100:.1f}%)")
    logging.info(f"    飞地式: {outlying_count} ({outlying_count/total_patches*100:.1f}%)")
    
    return df

def process_chunk_lei(growth_chunk, start_urban_chunk, city_id_chunk, 
                     period, start_patch_id, x_offset, y_offset):
    """
    处理单个数据块的LEI计算
    
    参数:
        growth_chunk (np.ndarray): 增长数据块
        start_urban_chunk (np.ndarray): 起始建成区数据块
        city_id_chunk (np.ndarray): 城市ID数据块
        period (tuple): 时间段
        start_patch_id (int): 起始斑块ID
        x_offset (int): X偏移量
        y_offset (int): Y偏移量
    
    返回:
        pd.DataFrame: 块的LEI分析结果
    """
    # 检查是否有增长像素
    if np.sum(growth_chunk) == 0:
        return pd.DataFrame()
    
    # 识别增长斑块
    labeled_patches, num_patches = identify_growth_patches(growth_chunk)
    
    if num_patches == 0:
        return pd.DataFrame()
    
    # 计算分区统计（不再需要全局缓冲区，函数内部为每个斑块创建缓冲区）
    stats_dict = calculate_zonal_statistics(
        labeled_patches, num_patches, city_id_chunk,
        growth_chunk, None, start_urban_chunk,  # buffer_zone设为None
        x_offset, y_offset
    )
    
    if len(stats_dict['patch_ids']) == 0:
        return pd.DataFrame()
    
    # 调整斑块ID（加上全局偏移）
    stats_dict['patch_ids'] = stats_dict['patch_ids'] + start_patch_id - 1
    
    # 计算LEI值
    chunk_results = calculate_lei_values(stats_dict, period)
    
    return chunk_results

def process_chunk_wrapper(args):
    """
    多进程处理的包装函数（支持重叠区域，性能优化版）
    
    参数:
        args (tuple): 包含所有处理参数的元组
    
    返回:
        pd.DataFrame: 块的LEI分析结果
    """
    try:
        (y_idx, x_idx, period, height, width, 
         growth_file, start_urban_file, city_id_raster, 
         global_patch_id_start) = args
        
        # 计算当前块的范围
        y_start = y_idx * CHUNK_SIZE
        x_start = x_idx * CHUNK_SIZE
        y_end = min(y_start + CHUNK_SIZE, height)
        x_end = min(x_start + CHUNK_SIZE, width)
        
        # 创建窗口
        from rasterio.windows import Window
        window = Window(x_start, y_start, x_end - x_start, y_end - y_start)
        
        # 🚀 性能优化：先检查核心区域是否有增长数据，避免不必要的处理
        try:
            with rasterio.open(growth_file) as src:
                growth_core = src.read(1, window=window)
                if np.sum(growth_core) == 0:
                    return pd.DataFrame()
        except Exception as e:
            logging.warning(f"预检查块 ({y_idx}, {x_idx}) 时发生错误: {e}")
            return pd.DataFrame()
        
        # 使用带重叠区域的数据加载
        growth_chunk_ext, core_slice = load_raster_chunk_with_overlap(
            growth_file, window, OVERLAP_SIZE, height, width, "增长"
        )
        
        start_urban_chunk_ext, _ = load_raster_chunk_with_overlap(
            start_urban_file, window, OVERLAP_SIZE, height, width, "起始建成区"
        )
        city_id_chunk_ext, _ = load_raster_chunk_with_overlap(
            city_id_raster, window, OVERLAP_SIZE, height, width, "城市ID"
        )
        
        # 在扩展数据上处理LEI计算
        # 💡 优化：由于GISA栅格差值数据和CITY_ID_RASTER坐标系统完全一致，
        # 可以直接使用扩展窗口的起始坐标作为偏移量
        ext_window_x_start = max(0, x_start - OVERLAP_SIZE)
        ext_window_y_start = max(0, y_start - OVERLAP_SIZE)
        
        chunk_results_ext = process_chunk_lei(
            growth_chunk_ext, start_urban_chunk_ext, city_id_chunk_ext,
            period, global_patch_id_start, ext_window_x_start, ext_window_y_start
        )
        
        # 🚀 性能优化：及时释放内存
        del growth_chunk_ext, start_urban_chunk_ext, city_id_chunk_ext
        
        # 只保留质心位于核心区域内的斑块
        if not chunk_results_ext.empty:
            # 计算核心区域的边界（在原始坐标系中）
            core_x_min, core_x_max = x_start, x_end
            core_y_min, core_y_max = y_start, y_end
            
            # 筛选质心位于核心区域内的斑块
            mask = (
                (chunk_results_ext['centroid_x'] >= core_x_min) &
                (chunk_results_ext['centroid_x'] < core_x_max) &
                (chunk_results_ext['centroid_y'] >= core_y_min) &
                (chunk_results_ext['centroid_y'] < core_y_max)
            )
            chunk_results = chunk_results_ext[mask].copy()
            del chunk_results_ext  # 🚀 性能优化：及时释放内存
            return chunk_results
        
        return pd.DataFrame()
        
    except Exception as e:
        logging.warning(f"处理块 ({y_idx}, {x_idx}) 时发生错误: {e}")
        return pd.DataFrame()

def process_single_period_chunked(period, raster_info):
    """
    使用分块策略处理单个时间段的LEI计算
    
    参数:
        period (tuple): 时间段 (end_year, start_year)
        raster_info (dict): 栅格信息字典
    
    返回:
        pd.DataFrame: 该时间段的LEI分析结果
    """
    end_year, start_year = period
    logging.info(f"\n处理时间段: {end_year}-{start_year}")
    
    try:
        # 构建文件路径
        growth_file = GROWTH_DATA_DIR / f"Growth_{end_year}-{start_year}.tif"
        start_urban_file = URBAN_DATA_DIR / f"GISA_Africa_{start_year}_binary.tif"
        
        # 检查文件存在性
        if not growth_file.exists():
            logging.error(f"增长文件不存在: {growth_file}")
            return pd.DataFrame()
        
        if not start_urban_file.exists():
            logging.error(f"起始年份文件不存在: {start_urban_file}")
            return pd.DataFrame()
        
        # 计算分块参数（使用优化的块大小）
        height = raster_info['height']
        width = raster_info['width']
        
        num_chunks_y = (height + CHUNK_SIZE - 1) // CHUNK_SIZE
        num_chunks_x = (width + CHUNK_SIZE - 1) // CHUNK_SIZE
        total_chunks = num_chunks_y * num_chunks_x
        
        logging.info(f"  将分为 {total_chunks} 个块处理 ({num_chunks_y}x{num_chunks_x})")
        logging.info(f"  块大小: {CHUNK_SIZE}x{CHUNK_SIZE}")
        logging.info(f"  重叠区域: {OVERLAP_SIZE} 像素（解决边界效应）")
        logging.info(f"  批处理大小: {BATCH_SIZE}")
        
        # 存储所有块的结果
        all_chunk_results = []
        global_patch_id = 1  # 全局斑块ID计数器
        
        # 创建块索引列表
        chunk_indices = []
        for y_idx in range(num_chunks_y):
            for x_idx in range(num_chunks_x):
                chunk_indices.append((y_idx, x_idx))
        
        # 分批处理块
        from rasterio.windows import Window
        
        # 创建临时CSV文件用于增量保存
        temp_output_file = OUTPUT_DIR / f"lei_analysis_{end_year}-{start_year}_temp.csv"
        
        # 添加总体进度条
        total_batches = (len(chunk_indices) + BATCH_SIZE - 1) // BATCH_SIZE
        batch_pbar = tqdm(range(0, len(chunk_indices), BATCH_SIZE), 
                         desc=f"批处理 {end_year}-{start_year}", 
                         unit="批次")
        
        for batch_start in batch_pbar:
            batch_end = min(batch_start + BATCH_SIZE, len(chunk_indices))
            batch_indices = chunk_indices[batch_start:batch_end]
            
            # 更新进度条描述，显示预估剩余时间
            current_batch = batch_start // BATCH_SIZE + 1
            batch_pbar.set_description(f"批处理 {end_year}-{start_year} ({current_batch}/{total_batches})")
            
            # 处理当前批次的块
            chunk_pbar = tqdm(batch_indices, 
                            desc=f"处理块 (批次 {current_batch})", 
                            unit="块", 
                            leave=False)
            
            for y_idx, x_idx in chunk_pbar:
                # 计算当前块的范围
                y_start = y_idx * CHUNK_SIZE
                x_start = x_idx * CHUNK_SIZE
                y_end = min(y_start + CHUNK_SIZE, height)
                x_end = min(x_start + CHUNK_SIZE, width)
                
                # 创建窗口
                window = Window(x_start, y_start, x_end - x_start, y_end - y_start)
                
                # 加载当前块的数据（带重叠区域）
                try:
                    # 使用带重叠区域的数据加载
                    growth_chunk_ext, core_slice = load_raster_chunk_with_overlap(
                        growth_file, window, OVERLAP_SIZE, height, width, "增长"
                    )
                    
                    # 提前检查核心区域是否有增长数据（避免无效处理）
                    growth_core = growth_chunk_ext[core_slice]
                    if np.sum(growth_core) == 0:
                        del growth_chunk_ext, growth_core  # 及时释放内存
                        continue
                    
                    start_urban_chunk_ext, _ = load_raster_chunk_with_overlap(
                        start_urban_file, window, OVERLAP_SIZE, height, width, "起始建成区"
                    )
                    city_id_chunk_ext, _ = load_raster_chunk_with_overlap(
                        CITY_ID_RASTER, window, OVERLAP_SIZE, height, width, "城市ID"
                    )
                    
                    # 在扩展数据上处理LEI计算
                    # 💡 优化：由于GISA栅格差值数据和CITY_ID_RASTER坐标系统完全一致，
                    # 可以直接使用扩展窗口的起始坐标作为偏移量
                    ext_window_x_start = max(0, x_start - OVERLAP_SIZE)
                    ext_window_y_start = max(0, y_start - OVERLAP_SIZE)
                    
                    chunk_results_ext = process_chunk_lei(
                        growth_chunk_ext, start_urban_chunk_ext, city_id_chunk_ext,
                        period, global_patch_id, ext_window_x_start, ext_window_y_start
                    )
                    
                    # 只保留质心位于核心区域内的斑块
                    if not chunk_results_ext.empty:
                        # 计算核心区域的边界（在原始坐标系中）
                        core_x_min, core_x_max = x_start, x_end
                        core_y_min, core_y_max = y_start, y_end
                        
                        # 筛选质心位于核心区域内的斑块
                        mask = (
                            (chunk_results_ext['centroid_x'] >= core_x_min) &
                            (chunk_results_ext['centroid_x'] < core_x_max) &
                            (chunk_results_ext['centroid_y'] >= core_y_min) &
                            (chunk_results_ext['centroid_y'] < core_y_max)
                        )
                        chunk_results = chunk_results_ext[mask].copy()
                        
                        if not chunk_results.empty:
                            all_chunk_results.append(chunk_results)
                            global_patch_id += len(chunk_results)
                            
                            # 每处理完一个块就保存一次CSV（增量保存）
                            try:
                                # 如果是第一次保存，创建新文件；否则追加到现有文件
                                if temp_output_file.exists():
                                    # 读取现有数据
                                    existing_data = pd.read_csv(temp_output_file)
                                    # 合并新数据
                                    combined_data = pd.concat([existing_data, chunk_results], ignore_index=True)
                                else:
                                    combined_data = chunk_results
                                
                                # 保存到临时文件
                                combined_data.to_csv(temp_output_file, index=False, encoding='utf-8')
                                
                                # 更新块进度条描述，显示已保存的斑块数
                                chunk_pbar.set_description(f"处理块 (批次 {current_batch}) - 已保存 {len(combined_data)} 个斑块")
                                
                            except Exception as save_e:
                                logging.warning(f"保存块 ({y_idx}, {x_idx}) 结果时发生错误: {save_e}")
                    
                    # 及时释放内存
                    del growth_chunk_ext, start_urban_chunk_ext, city_id_chunk_ext, growth_core
                    if 'chunk_results_ext' in locals():
                        del chunk_results_ext
                    
                except Exception as e:
                    logging.warning(f"处理块 ({y_idx}, {x_idx}) 时发生错误: {e}")
                    continue
            
            # 批次处理完成后进行内存管理
            if check_memory_threshold():
                gc.collect()
                logging.info(f"批次 {current_batch} 完成，当前内存使用: {get_memory_usage():.1f} GB")
        
        # 关闭进度条
        batch_pbar.close()
        
        # 检查是否有临时保存的结果
        if temp_output_file.exists():
            # 从临时文件读取最终结果
            period_results = pd.read_csv(temp_output_file)
            
            # 将临时文件重命名为最终文件
            final_output_file = OUTPUT_DIR / f"lei_analysis_{end_year}-{start_year}.csv"
            temp_output_file.rename(final_output_file)
            
            logging.info(f"  时间段 {end_year}-{start_year} 处理完成，获得 {len(period_results)} 个斑块")
            logging.info(f"  结果已保存到: {final_output_file}")
            return period_results
        elif all_chunk_results:
            # 如果没有临时文件但有内存中的结果，使用原来的方式
            period_results = pd.concat(all_chunk_results, ignore_index=True)
            logging.info(f"  时间段 {end_year}-{start_year} 处理完成，获得 {len(period_results)} 个斑块")
            return period_results
        else:
            logging.warning(f"  时间段 {end_year}-{start_year} 没有有效结果")
            return pd.DataFrame()
            
    except Exception as e:
        logging.error(f"处理时间段 {end_year}-{start_year} 时发生错误: {e}")
        return pd.DataFrame()
    
def process_single_period_multiprocess(period, raster_info, use_multiprocess=False):
    """
    使用多进程策略处理单个时间段的LEI计算（可选）
    
    参数:
        period (tuple): 时间段 (end_year, start_year)
        raster_info (dict): 栅格信息字典
        use_multiprocess (bool): 是否使用多进程
    
    返回:
        pd.DataFrame: 该时间段的LEI分析结果
    """
    if not use_multiprocess:
        return process_single_period_chunked(period, raster_info)
    
    end_year, start_year = period
    logging.info(f"\n使用多进程处理时间段: {end_year}-{start_year}")
    
    try:
        # 构建文件路径
        growth_file = GROWTH_DATA_DIR / f"Growth_{end_year}-{start_year}.tif"
        start_urban_file = URBAN_DATA_DIR / f"GISA_Africa_{start_year}_binary.tif"
        
        # 检查文件存在性
        if not growth_file.exists():
            logging.error(f"增长文件不存在: {growth_file}")
            return pd.DataFrame()
        
        if not start_urban_file.exists():
            logging.error(f"起始年份文件不存在: {start_urban_file}")
            return pd.DataFrame()
        
        # 计算分块参数
        height = raster_info['height']
        width = raster_info['width']
        
        num_chunks_y = (height + CHUNK_SIZE - 1) // CHUNK_SIZE
        num_chunks_x = (width + CHUNK_SIZE - 1) // CHUNK_SIZE
        total_chunks = num_chunks_y * num_chunks_x
        
        # 🚀 性能优化：预过滤空块
        valid_chunks = prefilter_empty_chunks(growth_file, height, width)
        
        if not valid_chunks:
            logging.warning(f"  时间段 {end_year}-{start_year} 没有有效的增长数据")
            return pd.DataFrame()
        
        logging.info(f"  多进程处理 {len(valid_chunks)} 个有效块 (总共 {total_chunks} 块)")
        logging.info(f"  使用进程数: {MAX_WORKERS}")
        logging.info(f"  性能提升: 跳过 {total_chunks - len(valid_chunks)} 个空块")
        
        # 准备多进程参数（仅处理有效块）
        chunk_args = []
        global_patch_id = 1
        
        for y_idx, x_idx in valid_chunks:
            args = (
                y_idx, x_idx, period, height, width,
                growth_file, start_urban_file, CITY_ID_RASTER,
                global_patch_id
            )
            chunk_args.append(args)
            global_patch_id += 1000  # 为每个块预留足够的ID空间
        
        # 多进程处理
        all_chunk_results = []
        failed_chunks = 0
        
        # 🚀 内存监控：记录初始内存使用
        initial_memory = get_memory_usage()
        logging.info(f"  多进程开始前内存使用: {initial_memory:.1f} GB")
        
        # 🔧 保守的多进程策略：分批处理，避免同时启动过多进程
        batch_size = min(MAX_WORKERS, 2)  # 每批最多2个进程
        logging.info(f"  采用分批处理策略: 每批 {batch_size} 个进程")
        
        # 创建临时CSV文件用于增量保存（多进程模式）
        temp_output_file = OUTPUT_DIR / f"lei_analysis_{end_year}-{start_year}_temp_mp.csv"
        
        # 添加多进程批次进度条
        total_mp_batches = (len(chunk_args) + batch_size - 1) // batch_size
        mp_batch_pbar = tqdm(range(0, len(chunk_args), batch_size), 
                            desc=f"多进程批处理 {end_year}-{start_year}", 
                            unit="批次")
        
        for batch_start in mp_batch_pbar:
            batch_end = min(batch_start + batch_size, len(chunk_args))
            batch_args = chunk_args[batch_start:batch_end]
            
            current_mp_batch = batch_start//batch_size + 1
            mp_batch_pbar.set_description(f"多进程批处理 {end_year}-{start_year} ({current_mp_batch}/{total_mp_batches})")
            logging.info(f"  处理批次 {current_mp_batch}/{total_mp_batches}: {len(batch_args)} 个块")
            
            # 检查内存状态
            current_memory = get_memory_usage()
            if current_memory > available_memory_gb * 0.6:  # 如果内存使用超过60%
                logging.warning(f"  内存使用较高 ({current_memory:.1f} GB)，强制垃圾回收")
                gc.collect()
                time.sleep(1)  # 等待垃圾回收完成
            
            with ProcessPoolExecutor(max_workers=len(batch_args)) as executor:
                # 提交当前批次的任务
                future_to_chunk = {executor.submit(process_chunk_wrapper, args): args 
                                 for args in batch_args}
                
                # 收集当前批次的结果
                chunk_future_pbar = tqdm(as_completed(future_to_chunk), 
                                        total=len(batch_args), 
                                        desc=f"收集结果 (批次 {current_mp_batch})",
                                        leave=False)
                
                for future in chunk_future_pbar:
                    try:
                        chunk_results = future.result(timeout=600)  # 10分钟超时
                        if not chunk_results.empty:
                            all_chunk_results.append(chunk_results)
                            
                            # 多进程模式下的增量保存
                            try:
                                if temp_output_file.exists():
                                    existing_data = pd.read_csv(temp_output_file)
                                    combined_data = pd.concat([existing_data, chunk_results], ignore_index=True)
                                else:
                                    combined_data = chunk_results
                                
                                combined_data.to_csv(temp_output_file, index=False, encoding='utf-8')
                                chunk_future_pbar.set_description(f"收集结果 (批次 {current_mp_batch}) - 已保存 {len(combined_data)} 个斑块")
                                
                            except Exception as save_e:
                                logging.warning(f"多进程保存结果时发生错误: {save_e}")
                        
                        # 🚀 实时内存监控
                        current_memory = get_memory_usage()
                        if current_memory > available_memory_gb * 0.7:  # 70%阈值警告
                            logging.warning(f"  内存使用警告: {current_memory:.1f} GB")
                            gc.collect()  # 强制垃圾回收
                            
                    except Exception as e:
                        args = future_to_chunk[future]
                        failed_chunks += 1
                        if "oom-kill" in str(e).lower() or "memory" in str(e).lower() or "terminated abruptly" in str(e).lower():
                            logging.error(f"进程被终止 (可能内存不足) 块 ({args[0]}, {args[1]}): {e}")
                        else:
                            logging.warning(f"多进程处理块 ({args[0]}, {args[1]}) 时发生错误: {e}")
            
            # 批次间休息，释放内存
            if batch_end < len(chunk_args):
                gc.collect()
                time.sleep(0.5)  # 短暂休息
        
        # 关闭多进程进度条
        mp_batch_pbar.close()
        
        # 🚀 内存监控：记录最终内存使用
        final_memory = get_memory_usage()
        logging.info(f"  多进程完成后内存使用: {final_memory:.1f} GB (变化: {final_memory-initial_memory:+.1f} GB)")
        if failed_chunks > 0:
            logging.warning(f"  失败块数: {failed_chunks}/{len(chunk_args)} ({failed_chunks/len(chunk_args)*100:.1f}%)")
        
        # 检查是否有临时保存的结果（多进程模式）
        if temp_output_file.exists():
            # 从临时文件读取最终结果
            period_results = pd.read_csv(temp_output_file)
            # 重新分配连续的patch_id
            period_results['patch_id'] = range(1, len(period_results) + 1)
            
            # 将临时文件重命名为最终文件
            final_output_file = OUTPUT_DIR / f"lei_analysis_{end_year}-{start_year}.csv"
            period_results.to_csv(final_output_file, index=False, encoding='utf-8')
            temp_output_file.unlink()  # 删除临时文件
            
            logging.info(f"  多进程时间段 {end_year}-{start_year} 处理完成，获得 {len(period_results)} 个斑块")
            logging.info(f"  结果已保存到: {final_output_file}")
            return period_results
        elif all_chunk_results:
            # 如果没有临时文件但有内存中的结果，使用原来的方式
            period_results = pd.concat(all_chunk_results, ignore_index=True)
            # 重新分配连续的patch_id
            period_results['patch_id'] = range(1, len(period_results) + 1)
            logging.info(f"  多进程时间段 {end_year}-{start_year} 处理完成，获得 {len(period_results)} 个斑块")
            return period_results
        elif failed_chunks > len(chunk_args) * 0.5:  # 如果超过50%的块失败
            logging.error(f"  多进程模式失败率过高 ({failed_chunks/len(chunk_args)*100:.1f}%)，建议使用单进程模式")
            logging.info(f"  🔄 自动切换到单进程模式重试...")
            # 自动降级到单进程模式
            return process_single_period_chunked(period, raster_info)
        else:
            logging.warning(f"  多进程时间段 {end_year}-{start_year} 没有有效结果")
            return pd.DataFrame()
        
    except Exception as e:
        logging.error(f"多进程处理时间段 {end_year}-{start_year} 时发生错误: {e}")
        return pd.DataFrame()

# ==================== 主函数 ====================

def main():
    """
    主函数：执行所有时间段的LEI统计分析（本地版本）
    """
    # 声明全局变量（必须在使用之前声明）
    global CHUNK_SIZE, BATCH_SIZE
    
    # 本地版本：自动处理所有时间段，无需命令行参数
    print("\n=== 本地电脑LEI计算工具 ===")
    print(f"将处理 {len(TIME_PERIODS)} 个时间段")
    print("处理模式：单进程分块处理（内存优化）")
    
    # 询问用户是否要使用多进程模式
    use_multiprocess = False
    try:
        user_input = input("\n是否使用多进程模式？(y/N): ").strip().lower()
        if user_input in ['y', 'yes', '是']:
            use_multiprocess = True
            print("✅ 已选择多进程模式")
        else:
            print("✅ 已选择单进程模式（推荐）")
    except:
        print("✅ 默认使用单进程模式")
    
    # 处理所有时间段
    all_results = []
    total_start_time = time.time()
    
    for i, period_str in enumerate(TIME_PERIODS, 1):
        # 解析时间段
        end_year, start_year = map(int, period_str.split())
        period = (end_year, start_year)
        period_display = f"{end_year}-{start_year}"
        
        print(f"\n{'='*60}")
        print(f"处理进度: {i}/{len(TIME_PERIODS)} - 时间段 {period_display}")
        print(f"{'='*60}")
    
        # 设置日志
        log_file = setup_logging(period_display)
        logging.info(f"开始处理时间段 {period_display} 的LEI统计分析")
        logging.info(f"日志文件: {log_file}")
        
        # 处理模式说明和内存检查
        current_memory = get_memory_usage()
        available_memory = psutil.virtual_memory().available / (1024 ** 3)
        
        if use_multiprocess:
            logging.info("💡 使用多进程处理模式，适用于CPU密集型任务")
            logging.info(f"💡 进程数: {MAX_WORKERS}")
            
            # 🚀 内存安全检查 (保守策略)
            estimated_total_memory = MAX_WORKERS * estimated_memory_per_process
            if estimated_total_memory > available_memory * 0.5:
                logging.warning(f"⚠️  内存可能不足！采用保守策略")
                logging.warning(f"   预估需要: {estimated_total_memory:.1f} GB")
                logging.warning(f"   可用内存: {available_memory:.1f} GB")
                logging.warning(f"   将使用分批处理策略，每批最多2个进程")
            else:
                logging.info(f"✅ 内存充足 (预估需要: {estimated_total_memory:.1f} GB, 可用: {available_memory:.1f} GB)")
            logging.info(f"🔧 保守策略: 分批处理，避免进程被意外终止")
        else:
            logging.info("💡 使用单进程分块处理策略，内存使用已优化")
            logging.info(f"✅ 单进程模式内存安全 (当前: {current_memory:.1f} GB, 可用: {available_memory:.1f} GB)")
        
        logging.info(f"💡 块大小: {CHUNK_SIZE}x{CHUNK_SIZE}")
        logging.info(f"💡 重叠区域: {OVERLAP_SIZE} 像素（解决边界效应问题）")
        logging.info(f"💡 批处理大小: {BATCH_SIZE}")
        logging.info(f"💡 当前内存使用: {get_memory_usage():.1f} GB")
        
        # 检查输入文件和目录（只在第一次检查）
        if i == 1:
            if not CITY_ID_RASTER.exists():
                logging.error(f"城市ID栅格文件不存在: {CITY_ID_RASTER}")
                return
            
            if not URBAN_DATA_DIR.exists():
                logging.error(f"建成区数据目录不存在: {URBAN_DATA_DIR}")
                return
            
            if not GROWTH_DATA_DIR.exists():
                logging.error(f"增长数据目录不存在: {GROWTH_DATA_DIR}")
                return
            
            # 创建输出目录
            OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
            logging.info(f"输出目录: {OUTPUT_DIR}")
            
            # 获取栅格信息（只需要获取一次）
            raster_info = get_raster_info()
        
        # 开始处理当前时间段
        start_time = time.time()
        
        try:
            # 处理指定时间段（根据用户选择使用单进程或多进程）
            if use_multiprocess:
                period_results = process_single_period_multiprocess(period, raster_info, use_multiprocess=True)
            else:
                period_results = process_single_period_chunked(period, raster_info)
            
            if not period_results.empty:
                # 统计结果（CSV文件已在处理过程中保存）
                total_patches = len(period_results)
                total_cities = period_results['city_id'].nunique()
                
                # 检查最终输出文件是否存在
                output_file = OUTPUT_DIR / f"lei_analysis_{period_display}.csv"
                if not output_file.exists():
                    # 如果最终文件不存在，手动保存一次
                    period_results.to_csv(output_file, index=False, encoding='utf-8')
                    logging.info(f"结果已保存到: {output_file}")
                
                logging.info(f"\n=== 时间段 {period_display} 统计结果 ===")
                logging.info(f"总斑块数: {total_patches:,}")
                logging.info(f"涉及城市数: {total_cities}")
                
                # 按增长类型统计
                growth_type_stats = period_results['growth_type'].value_counts()
                logging.info("\n增长类型统计:")
                for growth_type, count in growth_type_stats.items():
                    percentage = (count / total_patches) * 100
                    logging.info(f"  {growth_type}: {count:,} ({percentage:.1f}%)")
                
                logging.info(f"\n最终结果文件: {output_file}")
                
                # 添加到总结果中
                period_results['period'] = period_display
                all_results.append(period_results)
                
                # 处理完成统计
                end_time = time.time()
                period_time = end_time - start_time
                
                print(f"✅ 时间段 {period_display} 处理完成！")
                print(f"   斑块数: {total_patches:,}, 城市数: {total_cities}")
                print(f"   处理时间: {period_time:.1f} 秒")
                
            else:
                logging.error(f"时间段 {period_display} 没有产生有效结果")
                print(f"❌ 时间段 {period_display} 处理失败")
                
        except Exception as e:
            logging.error(f"处理时间段 {period_display} 时发生错误: {e}")
            import traceback
            logging.error(traceback.format_exc())
            print(f"❌ 时间段 {period_display} 处理出错: {e}")
            continue
    
    # 所有时间段处理完成后的总结
    total_end_time = time.time()
    total_processing_time = total_end_time - total_start_time
    
    print(f"\n{'='*60}")
    print("=== 所有时间段处理完成 ===")
    print(f"{'='*60}")
    
    if all_results:
        # 合并所有结果
        combined_results = pd.concat(all_results, ignore_index=True)
        combined_output_file = OUTPUT_DIR / "lei_analysis_all_periods.csv"
        combined_results.to_csv(combined_output_file, index=False, encoding='utf-8')
        
        # 总体统计
        total_patches_all = len(combined_results)
        total_cities_all = combined_results['city_id'].nunique()
        successful_periods = len(all_results)
        
        print(f"✅ 成功处理: {successful_periods}/{len(TIME_PERIODS)} 个时间段")
        print(f"📊 总斑块数: {total_patches_all:,}")
        print(f"🏙️  总城市数: {total_cities_all}")
        print(f"⏱️  总处理时间: {total_processing_time:.1f} 秒")
        print(f"⚡ 平均处理速度: {total_patches_all/total_processing_time:.1f} 斑块/秒")
        print(f"💾 最终内存使用: {get_memory_usage():.1f} GB")
        print(f"\n📁 合并结果已保存到: {combined_output_file}")
        
        # 按增长类型的总体统计
        print("\n📈 总体增长类型统计:")
        total_growth_stats = combined_results['growth_type'].value_counts()
        for growth_type, count in total_growth_stats.items():
            percentage = (count / total_patches_all) * 100
            print(f"   {growth_type}: {count:,} ({percentage:.1f}%)")
            
    else:
        print("❌ 没有成功处理任何时间段")
    
    print(f"\n🎉 本地LEI计算任务全部完成！")

if __name__ == "__main__":
    main()