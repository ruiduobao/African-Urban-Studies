# -*- coding: utf-8 -*-
"""
调试面板数据转换过程
检查特征在面板数据转换前后的变化

作者: 锐多宝 (ruiduobao)
创建时间: 2025年
"""

import pandas as pd
import logging
from pathlib import Path
from config import config
from data_processor import DataProcessor
from utils import categorize_features

def main():
    """调试面板数据转换过程"""
    print("=" * 60)
    print("调试面板数据转换过程")
    print("=" * 60)
    
    # 设置简单日志
    logging.basicConfig(level=logging.INFO)
    logger = logging.getLogger(__name__)
    
    try:
        # 1. 初始化数据处理器
        print("\n1. 初始化数据处理器...")
        processor = DataProcessor()
        
        # 2. 加载原始数据
        print("\n2. 加载原始数据...")
        raw_data = processor.load_data()
        print(f"原始数据形状: {raw_data.shape}")
        print(f"原始数据列数: {len(raw_data.columns)}")
        
        # 检查原始数据中的关键特征
        print("\n3. 检查原始数据中的关键特征...")
        
        # 地形因子
        terrain_features = ['DEM_MEAN', 'DEM_STD', 'SLOPE_MEAN', 'SLOPE_STD', 'DEM_std', 'ASPECT_MEA']
        found_terrain = [col for col in terrain_features if col in raw_data.columns]
        print(f"地形因子 - 期望: {len(terrain_features)} 个")
        print(f"地形因子 - 实际: {len(found_terrain)} 个")
        if found_terrain:
            print(f"地形因子 - 找到: {found_terrain}")
        
        # 区位因子
        location_features = ['longitude', 'latitude', 'distance_to_coast', 'distance_to_capital', 'ocean_distance_km', 'RIVER_DISTANCE_KM_MULTIPOINT']
        found_location = [col for col in location_features if col in raw_data.columns]
        print(f"区位因子 - 期望: {len(location_features)} 个")
        print(f"区位因子 - 实际: {len(found_location)} 个")
        if found_location:
            print(f"区位因子 - 找到: {found_location}")
        
        # 气候因子
        climate_features = ['TEMP_MEAN', 'TEMP_STD', 'PREC_MEAN', 'PREC_STD', 'PRECIP_MEAN', 'SOLAR_RADIATION_MEAN']
        found_climate = [col for col in climate_features if col in raw_data.columns]
        print(f"气候因子 - 期望: {len(climate_features)} 个")
        print(f"气候因子 - 实际: {len(found_climate)} 个")
        if found_climate:
            print(f"气候因子 - 找到: {found_climate}")
        
        # 人口因子
        population_features = [col for col in raw_data.columns if 'landscan_sum' in col]
        print(f"人口因子 - 实际: {len(population_features)} 个")
        if population_features:
            print(f"人口因子 - 示例: {population_features[:3]}")
        
        # 夜光因子
        ntl_features = [col for col in raw_data.columns if 'NTL' in col]
        print(f"夜光因子 - 实际: {len(ntl_features)} 个")
        if ntl_features:
            print(f"夜光因子 - 示例: {ntl_features[:3]}")
        
        # 4. 执行数据清洗（不包括面板数据转换）
        print("\n4. 执行数据清洗...")
        processor.raw_data = raw_data
        processor.validate_data()
        cleaned_data = processor.clean_data(
            remove_duplicates=True,
            handle_missing='mean',
            handle_outliers=False
        )
        print(f"清洗后数据形状: {cleaned_data.shape}")
        
        # 检查清洗后的特征
        print("\n5. 检查清洗后的特征...")
        found_terrain_cleaned = [col for col in terrain_features if col in cleaned_data.columns]
        found_location_cleaned = [col for col in location_features if col in cleaned_data.columns]
        found_climate_cleaned = [col for col in climate_features if col in cleaned_data.columns]
        population_features_cleaned = [col for col in cleaned_data.columns if 'landscan_sum' in col]
        ntl_features_cleaned = [col for col in cleaned_data.columns if 'NTL' in col]
        
        print(f"地形因子 (清洗后) - 实际: {len(found_terrain_cleaned)} 个")
        print(f"区位因子 (清洗后) - 实际: {len(found_location_cleaned)} 个")
        print(f"气候因子 (清洗后) - 实际: {len(found_climate_cleaned)} 个")
        print(f"人口因子 (清洗后) - 实际: {len(population_features_cleaned)} 个")
        print(f"夜光因子 (清洗后) - 实际: {len(ntl_features_cleaned)} 个")
        
        # 6. 执行面板数据转换
        print("\n6. 执行面板数据转换...")
        # 手动调用_calculate_expansion_variables方法
        processor.processed_data = cleaned_data
        processor._calculate_expansion_variables()
        panel_data = processor.processed_data
        print(f"面板数据形状: {panel_data.shape}")
        
        # 检查面板数据中的特征
        print("\n7. 检查面板数据中的特征...")
        found_terrain_panel = [col for col in terrain_features if col in panel_data.columns]
        found_location_panel = [col for col in location_features if col in panel_data.columns]
        found_climate_panel = [col for col in climate_features if col in panel_data.columns]
        population_features_panel = [col for col in panel_data.columns if 'landscan_sum' in col]
        ntl_features_panel = [col for col in panel_data.columns if 'NTL' in col]
        
        print(f"地形因子 (面板数据) - 实际: {len(found_terrain_panel)} 个")
        if found_terrain_panel:
            print(f"地形因子 (面板数据) - 找到: {found_terrain_panel}")
        
        print(f"区位因子 (面板数据) - 实际: {len(found_location_panel)} 个")
        if found_location_panel:
            print(f"区位因子 (面板数据) - 找到: {found_location_panel}")
        
        print(f"气候因子 (面板数据) - 实际: {len(found_climate_panel)} 个")
        if found_climate_panel:
            print(f"气候因子 (面板数据) - 找到: {found_climate_panel}")
        
        print(f"人口因子 (面板数据) - 实际: {len(population_features_panel)} 个")
        if population_features_panel:
            print(f"人口因子 (面板数据) - 示例: {population_features_panel[:3]}")
        
        print(f"夜光因子 (面板数据) - 实际: {len(ntl_features_panel)} 个")
        if ntl_features_panel:
            print(f"夜光因子 (面板数据) - 示例: {ntl_features_panel[:3]}")
        
        # 8. 检查面板数据的列名
        print("\n8. 面板数据的所有列名:")
        print(f"总列数: {len(panel_data.columns)}")
        print(f"前20列: {list(panel_data.columns[:20])}")
        
        # 9. 测试特征分类
        print("\n9. 测试特征分类...")
        feature_names = panel_data.columns.tolist()
        categorized_features = categorize_features(feature_names, config.feature_categories)
        
        print(f"\n特征分类结果:")
        for category, features in categorized_features.items():
            print(f"  {category}: {len(features)} 个特征")
            if features and len(features) <= 5:
                print(f"    特征: {features}")
            elif features:
                print(f"    示例: {features[:5]}")
        
        print("\n=" * 60)
        print("调试完成")
        print("=" * 60)
        
    except Exception as e:
        print(f"调试过程中发生错误: {e}")
        import traceback
        traceback.print_exc()

if __name__ == "__main__":
    main()