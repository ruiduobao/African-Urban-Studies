#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
检查处理后数据中的列名
目的：诊断为什么地形、区位、气候、人口、夜光因子没有被检测到
作者：锐多宝 (ruiduobao)
"""

import logging
from data_processor import DataProcessor
from config import config

# 设置简单的日志
logging.basicConfig(level=logging.INFO)

def main():
    print("检查处理后数据中的列名...")
    
    # 1. 创建数据处理器
    processor = DataProcessor()
    
    # 2. 加载原始数据
    print("\n1. 加载原始数据...")
    raw_data = processor.load_data()
    print(f"原始数据形状: {raw_data.shape}")
    print(f"原始数据列数: {len(raw_data.columns)}")
    
    # 检查原始数据中的关键特征
    print("\n2. 检查原始数据中的关键特征...")
    
    # 地形因子
    terrain_features = ['DEM_MEAN', 'SLOPE_MEAN', 'DEM_std', 'ASPECT_MEA']
    terrain_found = [col for col in terrain_features if col in raw_data.columns]
    print(f"地形因子 - 期望: {terrain_features}")
    print(f"地形因子 - 实际: {terrain_found}")
    
    # 区位因子
    location_features = ['longitude', 'latitude', 'ocean_distance_km', 'RIVER_DISTANCE_KM_MULTIPOINT']
    location_found = [col for col in location_features if col in raw_data.columns]
    print(f"区位因子 - 期望: {location_features}")
    print(f"区位因子 - 实际: {location_found}")
    
    # 气候因子
    climate_features = ['TEMP_MEAN', 'PRECIP_MEAN', 'SOLAR_RADIATION_MEAN']
    climate_found = [col for col in climate_features if col in raw_data.columns]
    print(f"气候因子 - 期望: {climate_features}")
    print(f"气候因子 - 实际: {climate_found}")
    
    # 人口因子
    population_cols = [col for col in raw_data.columns if 'landscan' in col.lower()]
    print(f"人口因子 - 实际: {len(population_cols)} 个")
    if population_cols:
        print(f"人口因子 - 示例: {population_cols[:3]}")
    
    # 夜光因子
    ntl_cols = [col for col in raw_data.columns if 'NTL' in col]
    print(f"夜光因子 - 实际: {len(ntl_cols)} 个")
    if ntl_cols:
        print(f"夜光因子 - 示例: {ntl_cols[:3]}")
    
    # 3. 处理数据
    print("\n3. 处理数据...")
    processed_data = processor.process_data(raw_data)
    print(f"处理后数据形状: {processed_data.shape}")
    print(f"处理后数据列数: {len(processed_data.columns)}")
    
    # 检查处理后数据中的关键特征
    print("\n4. 检查处理后数据中的关键特征...")
    
    # 地形因子
    terrain_found_processed = [col for col in terrain_features if col in processed_data.columns]
    print(f"地形因子 (处理后) - 期望: {terrain_features}")
    print(f"地形因子 (处理后) - 实际: {terrain_found_processed}")
    
    # 区位因子
    location_found_processed = [col for col in location_features if col in processed_data.columns]
    print(f"区位因子 (处理后) - 期望: {location_features}")
    print(f"区位因子 (处理后) - 实际: {location_found_processed}")
    
    # 气候因子
    climate_found_processed = [col for col in climate_features if col in processed_data.columns]
    print(f"气候因子 (处理后) - 期望: {climate_features}")
    print(f"气候因子 (处理后) - 实际: {climate_found_processed}")
    
    # 人口因子
    population_cols_processed = [col for col in processed_data.columns if 'landscan' in col.lower()]
    print(f"人口因子 (处理后) - 实际: {len(population_cols_processed)} 个")
    if population_cols_processed:
        print(f"人口因子 (处理后) - 示例: {population_cols_processed[:3]}")
    
    # 夜光因子
    ntl_cols_processed = [col for col in processed_data.columns if 'NTL' in col]
    print(f"夜光因子 (处理后) - 实际: {len(ntl_cols_processed)} 个")
    if ntl_cols_processed:
        print(f"夜光因子 (处理后) - 示例: {ntl_cols_processed[:3]}")
    
    # 5. 显示所有列名
    print("\n5. 处理后数据的所有列名:")
    all_cols = list(processed_data.columns)
    for i, col in enumerate(all_cols):
        print(f"  {i+1:3d}. {col}")
    
    print("\n检查完成")

if __name__ == "__main__":
    main()