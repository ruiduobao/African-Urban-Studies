#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
调试数据处理步骤
目的：跟踪地形、区位、气候因子在数据处理过程中的变化
作者：锐多宝 (ruiduobao)
"""

import logging
import pandas as pd
from data_processor import DataProcessor
from config import config

# 设置简单的日志
logging.basicConfig(level=logging.INFO)

def check_key_features(data, step_name):
    """检查关键特征是否存在"""
    print(f"\n=== {step_name} ===")
    print(f"数据形状: {data.shape}")
    
    # 地形因子
    terrain_features = ['DEM_MEAN', 'SLOPE_MEAN', 'DEM_std', 'ASPECT_MEA']
    terrain_found = [col for col in terrain_features if col in data.columns]
    print(f"地形因子: {len(terrain_found)}/{len(terrain_features)} - {terrain_found}")
    
    # 区位因子
    location_features = ['longitude', 'latitude', 'ocean_distance_km', 'RIVER_DISTANCE_KM_MULTIPOINT']
    location_found = [col for col in location_features if col in data.columns]
    print(f"区位因子: {len(location_found)}/{len(location_features)} - {location_found}")
    
    # 气候因子
    climate_features = ['TEMP_MEAN', 'PRECIP_MEAN', 'SOLAR_RADIATION_MEAN']
    climate_found = [col for col in climate_features if col in data.columns]
    print(f"气候因子: {len(climate_found)}/{len(climate_features)} - {climate_found}")
    
    # 人口因子
    population_cols = [col for col in data.columns if 'landscan' in col.lower()]
    print(f"人口因子: {len(population_cols)} 个")
    if population_cols:
        print(f"  示例: {population_cols[:3]}")
    
    # 夜光因子
    ntl_cols = [col for col in data.columns if 'NTL' in col]
    print(f"夜光因子: {len(ntl_cols)} 个")
    if ntl_cols:
        print(f"  示例: {ntl_cols[:3]}")

def main():
    print("调试数据处理步骤...")
    
    # 1. 创建数据处理器
    processor = DataProcessor()
    
    # 2. 加载原始数据
    print("\n1. 加载原始数据...")
    raw_data = processor.load_data()
    check_key_features(raw_data, "原始数据")
    
    # 3. 数据验证
    print("\n2. 数据验证...")
    processor.raw_data = raw_data
    processor.validate_data()
    check_key_features(processor.raw_data, "验证后数据")
    
    # 4. 数据清洗
    print("\n3. 数据清洗...")
    cleaned_data = processor.clean_data(
        remove_duplicates=True,
        handle_missing='mean',
        handle_outliers=False
    )
    check_key_features(cleaned_data, "清洗后数据")
    
    # 5. 特征工程（不包括面板数据转换）
    print("\n4. 特征工程（不包括面板数据转换）...")
    # 暂时跳过_calculate_expansion_variables，直接调用其他特征工程
    feature_data = processor.create_features(
        create_ratios=True,
        create_lags=False,
        create_interactions=False
    )
    check_key_features(feature_data, "特征工程后数据")
    
    # 6. 检查_calculate_expansion_variables方法的影响
    print("\n5. 面板数据转换前后对比...")
    print("转换前数据形状:", processor.processed_data.shape)
    
    # 保存转换前的数据
    before_panel = processor.processed_data.copy()
    
    # 执行面板数据转换
    processor._calculate_expansion_variables()
    
    print("转换后数据形状:", processor.processed_data.shape)
    check_key_features(processor.processed_data, "面板数据转换后")
    
    # 7. 比较转换前后的列
    print("\n6. 列变化分析...")
    before_cols = set(before_panel.columns)
    after_cols = set(processor.processed_data.columns)
    
    lost_cols = before_cols - after_cols
    new_cols = after_cols - before_cols
    
    print(f"丢失的列 ({len(lost_cols)} 个):")
    for col in sorted(lost_cols):
        print(f"  - {col}")
    
    print(f"\n新增的列 ({len(new_cols)} 个):")
    for col in sorted(new_cols):
        print(f"  + {col}")
    
    # 8. 检查关键特征是否在丢失列中
    key_features = ['DEM_MEAN', 'SLOPE_MEAN', 'DEM_std', 'ASPECT_MEA',
                   'longitude', 'latitude', 'ocean_distance_km', 'RIVER_DISTANCE_KM_MULTIPOINT',
                   'TEMP_MEAN', 'PRECIP_MEAN', 'SOLAR_RADIATION_MEAN']
    
    lost_key_features = [col for col in key_features if col in lost_cols]
    print(f"\n丢失的关键特征 ({len(lost_key_features)} 个):")
    for col in lost_key_features:
        print(f"  - {col}")
    
    print("\n调试完成")

if __name__ == "__main__":
    main()