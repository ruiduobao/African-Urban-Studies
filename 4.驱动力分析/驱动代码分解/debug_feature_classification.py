# -*- coding: utf-8 -*-
"""
调试特征分类问题
详细检查特征分类过程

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
    """调试特征分类问题"""
    print("=" * 60)
    print("调试特征分类问题")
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
        
        # 3. 检查原始数据中的关键特征
        print("\n3. 检查原始数据中的关键特征...")
        
        # 地形因子
        terrain_features = ['DEM_MEAN', 'SLOPE_MEAN', 'DEM_std', 'ASPECT_MEA']
        found_terrain = [col for col in terrain_features if col in raw_data.columns]
        print(f"地形因子 - 期望: {terrain_features}")
        print(f"地形因子 - 实际: {found_terrain}")
        
        # 区位因子
        location_features = ['longitude', 'latitude', 'ocean_distance_km', 'RIVER_DISTANCE_KM_MULTIPOINT']
        found_location = [col for col in location_features if col in raw_data.columns]
        print(f"区位因子 - 期望: {location_features}")
        print(f"区位因子 - 实际: {found_location}")
        
        # 气候因子
        climate_features = ['TEMP_MEAN', 'PRECIP_MEAN', 'SOLAR_RADIATION_MEAN']
        found_climate = [col for col in climate_features if col in raw_data.columns]
        print(f"气候因子 - 期望: {climate_features}")
        print(f"气候因子 - 实际: {found_climate}")
        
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
        
        # 4. 处理数据
        print("\n4. 处理数据...")
        try:
            processed_data = processor.process_data(raw_data)
            print(f"✅ 数据处理成功，形状: {processed_data.shape}")
        except Exception as e:
            print(f"❌ 错误: {e}")
            import traceback
            traceback.print_exc()
            return
        
        # 5. 检查处理后数据中的关键特征
        print("\n5. 检查处理后数据中的关键特征...")
        
        # 地形因子
        found_terrain_processed = [col for col in terrain_features if col in processed_data.columns]
        print(f"地形因子 (处理后) - 实际: {found_terrain_processed}")
        
        # 区位因子
        found_location_processed = [col for col in location_features if col in processed_data.columns]
        print(f"区位因子 (处理后) - 实际: {found_location_processed}")
        
        # 气候因子
        found_climate_processed = [col for col in climate_features if col in processed_data.columns]
        print(f"气候因子 (处理后) - 实际: {found_climate_processed}")
        
        # 人口因子
        population_features_processed = [col for col in processed_data.columns if 'landscan_sum' in col]
        print(f"人口因子 (处理后) - 实际: {len(population_features_processed)} 个")
        if population_features_processed:
            print(f"人口因子 (处理后) - 示例: {population_features_processed[:3]}")
        
        # 夜光因子
        ntl_features_processed = [col for col in processed_data.columns if 'NTL' in col]
        print(f"夜光因子 (处理后) - 实际: {len(ntl_features_processed)} 个")
        if ntl_features_processed:
            print(f"夜光因子 (处理后) - 示例: {ntl_features_processed[:3]}")
        
        # 6. 直接测试特征分类函数
        print("\n6. 直接测试特征分类函数...")
        
        # 使用处理后的数据列名
        feature_names = processed_data.columns.tolist()
        category_patterns = config.feature_categories
        
        print(f"\n特征分类模式:")
        for category, patterns in category_patterns.items():
            print(f"  {category}: {patterns}")
        
        # 执行特征分类
        categorized_features = categorize_features(feature_names, category_patterns)
        
        print(f"\n特征分类结果:")
        for category, features in categorized_features.items():
            print(f"  {category}: {len(features)} 个特征")
            if features and len(features) <= 5:
                print(f"    特征: {features}")
            elif features:
                print(f"    示例: {features[:5]}")
        
        # 7. 手动测试通配符匹配
        print("\n7. 手动测试通配符匹配...")
        
        # 测试人口因子匹配
        print("\n测试人口因子匹配:")
        population_patterns = ['landscan_sum*', '*landscan_sum*']
        for pattern in population_patterns:
            matched = []
            for feature in feature_names:
                if pattern.startswith('*') and pattern.endswith('*'):
                    substring = pattern[1:-1]
                    if substring in feature:
                        matched.append(feature)
                elif pattern.endswith('*'):
                    if feature.startswith(pattern[:-1]):
                        matched.append(feature)
                elif pattern.startswith('*'):
                    if feature.endswith(pattern[1:]):
                        matched.append(feature)
            print(f"  模式 '{pattern}' 匹配: {len(matched)} 个")
            if matched:
                print(f"    示例: {matched[:3]}")
        
        # 测试夜光因子匹配
        print("\n测试夜光因子匹配:")
        ntl_patterns = ['NTL*', '*NTL*']
        for pattern in ntl_patterns:
            matched = []
            for feature in feature_names:
                if pattern.startswith('*') and pattern.endswith('*'):
                    substring = pattern[1:-1]
                    if substring in feature:
                        matched.append(feature)
                elif pattern.endswith('*'):
                    if feature.startswith(pattern[:-1]):
                        matched.append(feature)
                elif pattern.startswith('*'):
                    if feature.endswith(pattern[1:]):
                        matched.append(feature)
            print(f"  模式 '{pattern}' 匹配: {len(matched)} 个")
            if matched:
                print(f"    示例: {matched[:3]}")
        
        print("\n=" * 60)
        print("调试完成")
        print("=" * 60)
        
    except Exception as e:
        print(f"❌ 错误: {e}")
        import traceback
        traceback.print_exc()

if __name__ == "__main__":
    main()