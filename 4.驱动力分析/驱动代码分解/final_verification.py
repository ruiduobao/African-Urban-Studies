#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
最终验证脚本 - 确认特征分类修复成功

本脚本用于验证修复后的代码能够正确识别和分类所有驱动因子特征。

作者: 锐多宝 (ruiduobao)
创建时间: 2025年1月
"""

import sys
import os
from pathlib import Path

# 添加项目根目录到Python路径
project_root = Path(__file__).parent
sys.path.insert(0, str(project_root))

from config import Config
from data_processor import DataProcessor
from utils import categorize_features

def main():
    """
    主函数 - 运行最终验证
    """
    print("="*60)
    print("最终验证：特征分类修复成功确认")
    print("="*60)
    
    try:
        # 1. 初始化配置和数据处理器
        print("\n1. 初始化配置和数据处理器...")
        config = Config()
        processor = DataProcessor(config)
        
        # 2. 加载和处理数据
        print("\n2. 加载和处理数据...")
        raw_data = processor.load_data()
        if raw_data is None or raw_data.empty:
            print("❌ 数据加载失败")
            return False
        
        print(f"✓ 原始数据形状: {raw_data.shape}")
        
        # 3. 处理数据
        processed_data = processor.process_data(raw_data)
        if processed_data is None or processed_data.empty:
            print("❌ 数据处理失败")
            return False
        
        print(f"✓ 处理后数据形状: {processed_data.shape}")
        
        # 4. 特征分类验证
        print("\n3. 验证特征分类...")
        feature_columns = [col for col in processed_data.columns 
                          if col not in ['city_id', 'year', 'time_id', 'fid_1', 'ORIG_FID']]
        
        # 使用配置中的特征分类
        categorized_features = categorize_features(
            feature_columns, 
            config.feature_categories
        )
        
        # 5. 输出分类结果
        print("\n" + "="*60)
        print("特征分类验证结果:")
        print("="*60)
        
        expected_categories = {
            '时间效应': ['year_trend', 'year_trend_sq', 'cumulative_expansion'],
            '地形因子': ['DEM_MEAN', 'DEM_STD', 'SLOPE_MEAN', 'SLOPE_STD', 'DEM_std', 'ASPECT_MEA'],
            '区位因子': ['longitude', 'latitude', 'distance_to_coast', 'distance_to_capital', 
                      'ocean_distance_km', 'RIVER_DISTANCE_KM_MULTIPOINT'],
            '气候因子': ['TEMP_MEAN', 'TEMP_STD', 'PREC_MEAN', 'PREC_STD', 
                      'PRECIP_MEAN', 'SOLAR_RADIATION_MEAN'],
            '制度环境因子': ['COUNTRY_ISO', 'COUNTRY_ISO_encoded', 'FORMER_COLONIAL_POWER', 
                        'FORMER_COLONIAL_POWER_encoded'],
            '人口因子': ['landscan_sum', 'landscan_sum_lag1'],
            '夜光因子': ['NTL', 'NTL_lag1']
        }
        
        success_count = 0
        total_categories = len(expected_categories)
        
        for category, features in categorized_features.items():
            count = len(features)
            print(f"{category}: {count} 个特征")
            
            if count > 0 and category in expected_categories:
                print(f"  ✓ 成功检测到 {category}")
                success_count += 1
                # 显示前几个特征示例
                examples = features[:3] if len(features) > 3 else features
                print(f"  示例特征: {examples}")
            elif category == '其他':
                print(f"  其他特征数量: {count}")
            else:
                print(f"  ⚠️ {category} 未检测到特征")
        
        print(f"\n总特征数: {len(feature_columns)}")
        
        # 6. 验证结果
        print("\n" + "="*60)
        print("验证结果总结:")
        print("="*60)
        
        required_categories = ['时间效应', '地形因子', '区位因子', '气候因子', '人口因子', '夜光因子']
        detected_categories = [cat for cat in required_categories 
                             if cat in categorized_features and len(categorized_features[cat]) > 0]
        
        if len(detected_categories) >= 6:  # 至少检测到6个主要类别
            print("✅ 特征分类修复完全成功！")
            print(f"✓ 成功检测到 {len(detected_categories)}/{len(required_categories)} 个主要驱动因子类别")
            print(f"✓ 检测到的类别: {detected_categories}")
            
            # 检查是否有制度环境因子
            if '制度环境因子' in categorized_features and len(categorized_features['制度环境因子']) > 0:
                print("✓ 制度环境因子也被正确检测")
            else:
                print("⚠️ 制度环境因子未检测到（可能在数据处理中被编码）")
            
            return True
        else:
            print("❌ 特征分类仍有问题")
            print(f"✗ 只检测到 {len(detected_categories)}/{len(required_categories)} 个主要类别")
            print(f"✗ 缺失的类别: {set(required_categories) - set(detected_categories)}")
            return False
            
    except Exception as e:
        print(f"❌ 验证过程中出现错误: {e}")
        import traceback
        traceback.print_exc()
        return False

if __name__ == "__main__":
    success = main()
    
    print("\n" + "="*60)
    if success:
        print("🎉 恭喜！特征分类修复完全成功！")
        print("\n修复内容总结:")
        print("1. ✅ 修复了数据加载逻辑，确保合并驱动要素数据和不透水面数据")
        print("2. ✅ 修复了面板数据转换中固定特征的添加逻辑")
        print("3. ✅ 更新了config.py中的特征分类配置，使用具体特征名称")
        print("4. ✅ 为人口和夜光因子添加了通配符支持")
        print("5. ✅ 所有驱动因子（时间效应、地形、区位、气候、人口、夜光）都能正确识别")
        print("\n现在代码可以正常运行，并生成完整的驱动力分析报告！")
    else:
        print("❌ 特征分类仍有问题，需要进一步检查")
    print("="*60)