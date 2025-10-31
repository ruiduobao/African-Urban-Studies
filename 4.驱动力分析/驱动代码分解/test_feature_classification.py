# -*- coding: utf-8 -*-
"""
测试特征分类功能
验证修改后的config.py中的特征分类是否正常工作

作者: 锐多宝 (ruiduobao)
创建时间: 2025年
"""

import sys
import pandas as pd
from pathlib import Path

# 添加当前目录到Python路径
sys.path.append(str(Path(__file__).parent))

# 导入自定义模块
from config import config
from utils import load_data_safely
from data_processor import DataProcessor

def test_feature_classification():
    """测试特征分类功能"""
    print("开始测试特征分类功能...")
    print("=" * 60)
    
    try:
        # 1. 初始化数据处理器
        print("1. 初始化数据处理器...")
        processor = DataProcessor(config)
        
        # 2. 加载数据（使用与main.py相同的方法）
        print("\n2. 加载数据...")
        raw_data = processor.load_data()
        if raw_data is None or raw_data.empty:
            print("❌ 数据加载失败")
            return
        
        print(f"✓ 数据加载成功，形状: {raw_data.shape}")
        print(f"✓ 列名示例: {list(raw_data.columns[:10])}")
        
        # 3. 运行完整的数据处理流程（使用与main.py相同的方法）
        print("\n3. 运行数据处理流程...")
        processed_data = processor.process_data(raw_data)
        
        # 4. 测试特征分类
        print("\n4. 测试特征分类...")
        feature_names = list(processed_data.columns)
        feature_categories = processor.categorize_features_by_type(feature_names)
        
        # 7. 显示分类结果
        print("\n" + "=" * 60)
        print("特征分类结果:")
        print("=" * 60)
        
        total_features = 0
        for category, features in feature_categories.items():
            print(f"{category}: {len(features)} 个特征")
            if len(features) > 0:
                print(f"  示例特征: {features[:5]}")
            total_features += len(features)
        
        print(f"\n总特征数: {total_features}")
        
        # 8. 检查是否有除了"时间效应"和"其他"之外的分类
        non_time_categories = [cat for cat in feature_categories.keys() 
                              if cat not in ['时间效应', '其他'] and len(feature_categories[cat]) > 0]
        
        if len(non_time_categories) > 0:
            print(f"\n✓ 成功检测到其他因子特征: {non_time_categories}")
            print("✓ 特征分类修复成功！")
        else:
            print("\n❌ 仍然只能检测到时间效应，特征分类需要进一步调整")
        
        # 9. 显示配置中的特征分类模式
        print("\n" + "=" * 60)
        print("配置中的特征分类模式:")
        print("=" * 60)
        for category, patterns in config.feature_categories.items():
            print(f"{category}: {patterns}")
        
        return feature_categories
        
    except Exception as e:
        print(f"❌ 测试失败: {e}")
        import traceback
        print(f"错误详情: {traceback.format_exc()}")
        return None

if __name__ == "__main__":
    result = test_feature_classification()
    
    if result:
        print("\n" + "=" * 60)
        print("测试完成")
        print("=" * 60)
    else:
        print("\n❌ 测试失败")