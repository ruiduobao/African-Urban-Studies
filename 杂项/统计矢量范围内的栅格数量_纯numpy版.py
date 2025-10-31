#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
纯numpy版矢量网格栅格统计工具
目的：完全不使用rasterstats库，采用纯numpy和rasterio进行超快速栅格统计

核心优化策略：
1. 使用纯numpy和rasterio进行栅格统计，避免rasterstats的性能瓶颈
2. 矢量栅化后直接进行数组运算，减少几何操作
3. 大分块处理(6000要素/块)，减少I/O次数
4. 内存映射读取栅格数据，提升读取效率
5. 多进程并行处理，充分利用CPU资源
6. 最小化几何操作和坐标转换
7. 批量I/O操作，减少文件访问次数

目标：比当前15秒/块快3-5倍，达到3-5秒/块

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
from typing import List, Dict, Any, Tuple, Optional
from concurrent.futures import ProcessPoolExecutor, as_completed
import multiprocessing as mp

import numpy as np
import pandas as pd
import geopandas as gpd
import rasterio
from rasterio.windows import Window
from rasterio.features import rasterize
from rasterio.transform import from_bounds
from rasterio.warp import transform_bounds, reproject, Resampling
from shapely.geometry import box, Polygon
from tqdm import tqdm
import psutil
import pickle
from numba import jit, prange

# 性能优化设置
warnings.filterwarnings('ignore')  # 忽略警告提升性能
os.environ['GDAL_DISABLE_READDIR_ON_OPEN'] = 'EMPTY_DIR'  # 禁用目录读取
os.environ['GDAL_MAX_DATASET_POOL_SIZE'] = '1000'  # 增大数据集池
os.environ['OMP_NUM_THREADS'] = '1'  # 避免numpy多线程冲突

class PureNumpyVectorRasterStats:
    """纯numpy版矢量栅格统计类"""
    
    def __init__(self):
        # 输入文件路径
        self.vector_path = r"F:\BaiduSyncdisk\论文\非洲城市发展和驱动力分析\制图\整体非洲不透水面格局\网格矢量\不透水面网格.shp"
        self.raster_path = r"F:\BaiduSyncdisk\论文\非洲城市发展和驱动力分析\数据\GISA_不透水面\逐年GISA_裁剪非洲\GISA_Africa_2021_binary.tif"
        
        # 输出目录设置
        self.output_dir = Path("输出结果")
        self.output_dir.mkdir(exist_ok=True)
        
        # 超高效配置参数
        self.chunk_size = 6000  # 大分块处理
        self.max_workers = min(6, psutil.cpu_count() - 1)  # 保留一个核心给系统
        self.memory_limit_gb = 35  # 内存使用限制
        
        # 输出文件路径
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        self.output_csv = self.output_dir / f"栅格统计结果_纯numpy版_{timestamp}.csv"
        self.output_shp = self.output_dir / f"网格统计结果_纯numpy版_{timestamp}.shp"
        self.log_file = self.output_dir / f"处理日志_纯numpy版_{timestamp}.log"
        self.checkpoint_file = self.output_dir / f"进度检查点_纯numpy版_{timestamp}.pkl"
        
        # 设置日志记录
        self.setup_logging()
        
        # 栅格数据缓存
        self.raster_data = None
        self.raster_transform = None
        self.raster_crs = None
        self.raster_bounds = None
        
    def setup_logging(self):
        """设置日志记录系统"""
        logging.basicConfig(
            level=logging.INFO,
            format='%(asctime)s - %(levelname)s - %(message)s',
            handlers=[
                logging.FileHandler(self.log_file, encoding='utf-8'),
                logging.StreamHandler(sys.stdout)
            ]
        )
        self.logger = logging.getLogger(__name__)
        
    def load_raster_info(self) -> bool:
        """加载栅格基本信息（不加载数据）"""
        try:
            self.logger.info(f"开始加载栅格信息: {self.raster_path}")
            
            with rasterio.open(self.raster_path) as src:
                # 获取栅格基本信息
                self.raster_transform = src.transform
                self.raster_crs = src.crs
                self.raster_bounds = src.bounds
                self.raster_shape = src.shape
                
                self.logger.info(f"栅格坐标系: {self.raster_crs}")
                self.logger.info(f"栅格范围: {self.raster_bounds}")
                self.logger.info(f"栅格尺寸: {self.raster_shape}")
                
                # 检查数据类型
                self.logger.info(f"栅格数据类型: {src.dtypes[0]}")
                
            self.logger.info("栅格信息加载完成")
            return True
            
        except Exception as e:
            self.logger.error(f"加载栅格信息失败: {e}")
            return False
    
    def load_vector_data(self) -> gpd.GeoDataFrame:
        """加载并预处理矢量数据"""
        try:
            self.logger.info(f"读取矢量数据: {self.vector_path}")
            
            # 读取矢量数据
            gdf = gpd.read_file(self.vector_path)
            self.logger.info(f"矢量要素数量: {len(gdf):,}")
            self.logger.info(f"矢量原始坐标系: {gdf.crs}")
            
            # 重投影到栅格坐标系
            if gdf.crs != self.raster_crs:
                self.logger.info(f"重投影矢量到栅格坐标系: {self.raster_crs}")
                gdf = gdf.to_crs(self.raster_crs)
            
            # 添加索引列用于后续匹配
            gdf['original_index'] = gdf.index
            
            # 初始化count列
            gdf['count'] = 0
            
            return gdf
            
        except Exception as e:
            self.logger.error(f"加载矢量数据失败: {e}")
            raise
    
    @staticmethod
    @jit(nopython=True)
    def count_pixels_in_mask(raster_data: np.ndarray, mask: np.ndarray) -> int:
        """使用numba加速的像素计数函数"""
        count = 0
        for i in prange(mask.shape[0]):
            for j in prange(mask.shape[1]):
                if mask[i, j] and raster_data[i, j] == 1:
                    count += 1
        return count
    
    def process_geometry_chunk(self, geometries: List[Polygon], indices: List[int]) -> List[Tuple[int, int]]:
        """处理几何要素块，返回索引和计数的列表"""
        results = []
        
        try:
            # 打开栅格文件用于读取
            with rasterio.open(self.raster_path) as src:
                # 计算所有几何要素的边界框
                bounds_list = [geom.bounds for geom in geometries]
                
                # 批量处理几何要素
                for i, (geom, bounds, idx) in enumerate(zip(geometries, bounds_list, indices)):
                    try:
                        # 计算几何要素在栅格中的窗口
                        left, bottom, right, top = bounds
                        
                        # 转换为栅格坐标
                        col_start, row_start = ~self.raster_transform * (left, top)
                        col_end, row_end = ~self.raster_transform * (right, bottom)
                        
                        # 确保坐标在有效范围内
                        row_start = max(0, int(row_start))
                        row_end = min(self.raster_shape[0], int(row_end) + 1)
                        col_start = max(0, int(col_start))
                        col_end = min(self.raster_shape[1], int(col_end) + 1)
                        
                        if row_start >= row_end or col_start >= col_end:
                            results.append((idx, 0))
                            continue
                        
                        # 创建读取窗口
                        window = Window(col_start, row_start, 
                                      col_end - col_start, row_end - row_start)
                        
                        # 读取窗口数据
                        window_data = src.read(1, window=window, masked=True)
                        
                        if window_data.size == 0:
                            results.append((idx, 0))
                            continue
                        
                        # 计算窗口的地理变换
                        window_transform = src.window_transform(window)
                        
                        # 栅化几何要素
                        mask = rasterize(
                            [geom],
                            out_shape=window_data.shape,
                            transform=window_transform,
                            fill=0,
                            default_value=1,
                            dtype=np.uint8
                        )
                        
                        # 计算掩膜内值为1的像素数量
                        # 处理masked数组，确保只计算有效像素
                        if hasattr(window_data, 'mask'):
                            valid_mask = ~window_data.mask
                            count = np.sum((window_data.data == 1) & (mask == 1) & valid_mask)
                        else:
                            count = np.sum((window_data == 1) & (mask == 1))
                        results.append((idx, int(count)))
                        
                    except Exception as e:
                        self.logger.warning(f"处理几何要素 {idx} 时出错: {e}")
                        results.append((idx, 0))
            
        except Exception as e:
            self.logger.error(f"处理几何要素块时出错: {e}")
            # 返回零值结果
            results = [(idx, 0) for idx in indices]
        
        return results
    
    def process_chunk(self, chunk_data: Tuple[int, gpd.GeoDataFrame]) -> List[Tuple[int, int]]:
        """处理单个数据块"""
        chunk_id, chunk_gdf = chunk_data
        
        try:
            # 提取几何要素和索引
            geometries = chunk_gdf.geometry.tolist()
            indices = chunk_gdf['original_index'].tolist()
            
            # 处理几何要素
            results = self.process_geometry_chunk(geometries, indices)
            
            return results
            
        except Exception as e:
            self.logger.error(f"处理数据块 {chunk_id} 时出错: {e}")
            # 返回零值结果
            indices = chunk_gdf['original_index'].tolist()
            return [(idx, 0) for idx in indices]
    
    def save_checkpoint(self, processed_chunks: int, results_dict: Dict[int, int]):
        """保存进度检查点"""
        checkpoint_data = {
            'processed_chunks': processed_chunks,
            'results_dict': results_dict,
            'timestamp': datetime.now()
        }
        
        with open(self.checkpoint_file, 'wb') as f:
            pickle.dump(checkpoint_data, f)
        
        self.logger.info(f"已保存进度检查点: 第 {processed_chunks} 块")
    
    def load_checkpoint(self) -> Tuple[int, Dict[int, int]]:
        """加载进度检查点"""
        if not self.checkpoint_file.exists():
            return 0, {}
        
        try:
            with open(self.checkpoint_file, 'rb') as f:
                checkpoint_data = pickle.load(f)
            
            processed_chunks = checkpoint_data.get('processed_chunks', 0)
            results_dict = checkpoint_data.get('results_dict', {})
            timestamp = checkpoint_data.get('timestamp')
            
            self.logger.info(f"加载进度检查点: 已处理 {processed_chunks} 块，时间: {timestamp}")
            return processed_chunks, results_dict
            
        except Exception as e:
            self.logger.warning(f"加载检查点失败: {e}，将重新开始处理")
            return 0, {}
    
    def run_analysis(self):
        """运行主要分析流程"""
        start_time = time.time()
        
        try:
            # 1. 加载栅格信息
            if not self.load_raster_info():
                return False
            
            # 2. 加载矢量数据
            gdf = self.load_vector_data()
            
            # 3. 检查是否有检查点
            start_chunk, results_dict = self.load_checkpoint()
            
            # 4. 分块处理
            total_chunks = (len(gdf) + self.chunk_size - 1) // self.chunk_size
            self.logger.info(f"分块大小: {self.chunk_size:,}")
            self.logger.info(f"总块数: {total_chunks}")
            
            if start_chunk > 0:
                self.logger.info(f"从第 {start_chunk + 1} 块继续处理")
            else:
                self.logger.info("开始全新处理")
            
            # 准备数据块
            chunks = []
            for i in range(start_chunk, total_chunks):
                start_idx = i * self.chunk_size
                end_idx = min((i + 1) * self.chunk_size, len(gdf))
                chunk_gdf = gdf.iloc[start_idx:end_idx].copy()
                chunks.append((i, chunk_gdf))
            
            # 5. 多进程处理数据块
            self.logger.info("开始处理数据块...")
            
            with ProcessPoolExecutor(max_workers=self.max_workers) as executor:
                # 提交所有任务
                future_to_chunk = {executor.submit(self.process_chunk, chunk): chunk[0] for chunk in chunks}
                
                # 使用tqdm显示进度
                with tqdm(total=len(chunks), desc="处理进度", 
                         unit="块", ncols=120) as pbar:
                    
                    for future in as_completed(future_to_chunk):
                        chunk_id = future_to_chunk[future]
                        
                        try:
                            # 获取处理结果
                            chunk_results = future.result()
                            
                            # 更新结果字典
                            for idx, count in chunk_results:
                                results_dict[idx] = count
                            
                            # 更新进度条
                            pbar.set_postfix({
                                '当前块': f"{chunk_id + 1}/{total_chunks}",
                                '要素数': len(chunk_results)
                            })
                            pbar.update(1)
                            
                            # 定期保存检查点
                            if (chunk_id + 1) % 10 == 0:
                                self.save_checkpoint(chunk_id + 1, results_dict)
                            
                        except Exception as e:
                            self.logger.error(f"处理块 {chunk_id} 时出错: {e}")
                            pbar.update(1)
            
            # 6. 更新原始数据框
            self.logger.info("更新矢量数据...")
            for idx, count in results_dict.items():
                gdf.loc[idx, 'count'] = count
            
            # 7. 保存结果
            self.save_results(gdf, results_dict)
            
            # 8. 清理检查点文件
            if self.checkpoint_file.exists():
                self.checkpoint_file.unlink()
                self.logger.info("已清理检查点文件")
            
            # 计算总耗时
            total_time = time.time() - start_time
            avg_time_per_chunk = total_time / total_chunks
            
            self.logger.info(f"处理完成！")
            self.logger.info(f"总耗时: {total_time:.2f} 秒")
            self.logger.info(f"平均每块耗时: {avg_time_per_chunk:.2f} 秒")
            self.logger.info(f"处理速度: {len(gdf) / total_time:.2f} 要素/秒")
            
            return True
            
        except Exception as e:
            self.logger.error(f"分析过程中出错: {e}")
            return False
    
    def save_results(self, gdf: gpd.GeoDataFrame, results_dict: Dict[int, int]):
        """保存处理结果"""
        try:
            # 保存CSV文件
            self.logger.info(f"保存CSV结果到: {self.output_csv}")
            result_df = pd.DataFrame([
                {'index': idx, 'count': count} 
                for idx, count in results_dict.items()
            ])
            result_df.to_csv(self.output_csv, index=False, encoding='utf-8-sig')
            
            # 保存矢量文件
            self.logger.info(f"保存矢量结果到: {self.output_shp}")
            gdf.to_file(self.output_shp, encoding='utf-8')
            
            # 输出统计信息
            total_count = sum(results_dict.values())
            non_zero_count = sum(1 for count in results_dict.values() if count > 0)
            
            self.logger.info(f"统计完成:")
            self.logger.info(f"  - 总要素数: {len(results_dict):,}")
            self.logger.info(f"  - 有值要素数: {non_zero_count:,}")
            self.logger.info(f"  - 总像素数: {total_count:,}")
            self.logger.info(f"  - 平均像素数: {total_count / len(results_dict):.2f}")
            
        except Exception as e:
            self.logger.error(f"保存结果时出错: {e}")

def main():
    """主函数"""
    print("=" * 80)
    print("纯numpy版矢量网格栅格统计工具")
    print("作者：锐多宝 (ruiduobao)")
    print("=" * 80)
    
    # 检查内存
    memory_info = psutil.virtual_memory()
    print(f"系统内存: {memory_info.total / (1024**3):.1f} GB")
    print(f"可用内存: {memory_info.available / (1024**3):.1f} GB")
    print(f"CPU核心数: {psutil.cpu_count()}")
    print("-" * 80)
    
    # 创建分析器实例
    analyzer = PureNumpyVectorRasterStats()
    
    # 运行分析
    success = analyzer.run_analysis()
    
    if success:
        print("\n✅ 分析成功完成！")
        print(f"📁 输出目录: {analyzer.output_dir}")
        print(f"📊 CSV结果: {analyzer.output_csv.name}")
        print(f"🗺️ 矢量结果: {analyzer.output_shp.name}")
        print(f"📝 日志文件: {analyzer.log_file.name}")
    else:
        print("\n❌ 分析失败，请检查日志文件")
        return 1
    
    return 0

if __name__ == "__main__":
    # 设置多进程启动方法
    mp.set_start_method('spawn', force=True)
    
    # 运行主程序
    exit_code = main()
    sys.exit(exit_code)