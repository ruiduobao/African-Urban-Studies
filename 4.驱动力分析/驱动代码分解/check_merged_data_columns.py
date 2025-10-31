# -*- coding: utf-8 -*-
"""
检查合并后数据的列名
用于诊断特征分类问题

作者: 锐多宝 (ruiduobao)
创建时间: 2025年
"""

import pandas as pd
import logging
from pathlib import Path
from config import config
from data_processor import DataProcessor
from utils import setup_logging

def main():
    """检查合并后数据的列名"""
    print("=" * 60)
    print("检查合并后数据的列名")
    print("=" * 60)
    
    # 设置简单日志
    logging.basicConfig(level=logging.INFO)
    logger = logging.getLogger(__name__)
    
    try:
        # 1. 初始化数据处理器
        print("\n1. 初始化数据处理器...")
        processor = DataProcessor()
        
        # 2. 加载数据
        print("\n2. 加载数据...")
        data = processor.load_data()
        
        print(f"\n合并后数据形状: {data.shape}")
        print(f"总列数: {len(data.columns)}")
        
        # 3. 按类型分析列名
        print("\n3. 按类型分析列名...")
        
        # 检查地形因子
        terrain_features = ['DEM_MEAN', 'SLOPE_MEAN', 'DEM_std', 'ASPECT_MEA']
        found_terrain = [col for col in terrain_features if col in data.columns]
        print(f"\n地形因子 (期望: {len(terrain_features)}, 实际: {len(found_terrain)}):")
        print(f"  期望: {terrain_features}")
        print(f"  实际: {found_terrain}")
        
        # 检查区位因子
        location_features = ['longitude', 'latitude', 'ocean_distance_km', 'RIVER_DISTANCE_KM_MULTIPOINT']
        found_location = [col for col in location_features if col in data.columns]
        print(f"\n区位因子 (期望: {len(location_features)}, 实际: {len(found_location)}):")
        print(f"  期望: {location_features}")
        print(f"  实际: {found_location}")
        
        # 检查气候因子
        climate_features = ['TEMP_MEAN', 'PRECIP_MEAN', 'SOLAR_RADIATION_MEAN']
        found_climate = [col for col in climate_features if col in data.columns]
        print(f"\n气候因子 (期望: {len(climate_features)}, 实际: {len(found_climate)}):")
        print(f"  期望: {climate_features}")
        print(f"  实际: {found_climate}")
        
        # 检查制度环境因子
        institution_features = ['COUNTRY_ISO', 'FORMER_COLONIAL_POWER']
        found_institution = [col for col in institution_features if col in data.columns]
        print(f"\n制度环境因子 (期望: {len(institution_features)}, 实际: {len(found_institution)}):")
        print(f"  期望: {institution_features}")
        print(f"  实际: {found_institution}")
        
        # 检查人口因子（通配符匹配）
        population_features = [col for col in data.columns if 'landscan_sum' in col]
        print(f"\n人口因子 (landscan_sum相关): {len(population_features)} 个")
        if population_features:
            print(f"  示例: {population_features[:5]}")
        
        # 检查夜光因子（通配符匹配）
        ntl_features = [col for col in data.columns if 'NTL' in col]
        print(f"\n夜光因子 (NTL相关): {len(ntl_features)} 个")
        if ntl_features:
            print(f"  示例: {ntl_features[:5]}")
        
        # 4. 显示所有列名（按字母顺序）
        print(f"\n4. 所有列名 (共{len(data.columns)}个):")
        all_columns = sorted(data.columns.tolist())
        for i, col in enumerate(all_columns):
            if i % 5 == 0:
                print()
            print(f"{col:30}", end=" ")
        print("\n")
        
        # 5. 检查是否有相似的列名
        print("\n5. 检查相似的列名...")
        
        # 检查DEM相关
        dem_cols = [col for col in data.columns if 'DEM' in col.upper()]
        print(f"DEM相关列: {dem_cols}")
        
        # 检查SLOPE相关
        slope_cols = [col for col in data.columns if 'SLOPE' in col.upper()]
        print(f"SLOPE相关列: {slope_cols}")
        
        # 检查经纬度相关
        coord_cols = [col for col in data.columns if any(x in col.lower() for x in ['lon', 'lat', 'coord'])]
        print(f"坐标相关列: {coord_cols}")
        
        # 检查距离相关
        distance_cols = [col for col in data.columns if 'distance' in col.lower()]
        print(f"距离相关列: {distance_cols}")
        
        # 检查温度相关
        temp_cols = [col for col in data.columns if 'TEMP' in col.upper()]
        print(f"温度相关列: {temp_cols}")
        
        # 检查降水相关
        precip_cols = [col for col in data.columns if any(x in col.upper() for x in ['PRECIP', 'PREC', 'RAIN'])]
        print(f"降水相关列: {precip_cols}")
        
        print("\n=" * 60)
        print("检查完成")
        print("=" * 60)
        
    except Exception as e:
        print(f"❌ 错误: {e}")
        import traceback
        traceback.print_exc()

if __name__ == "__main__":
    main()