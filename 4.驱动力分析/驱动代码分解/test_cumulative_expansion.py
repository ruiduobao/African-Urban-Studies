#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
测试cumulative_expansion模型性能
验证数据泄露问题是否已经解决
"""

import sys
import pandas as pd
from pathlib import Path

# 添加当前目录到路径
sys.path.append(str(Path(__file__).parent))

from config import config
from data_processor import DataProcessor
from model_analyzer import ModelAnalyzer

def test_cumulative_expansion_performance():
    """测试cumulative_expansion的模型性能"""
    print("=" * 60)
    print("测试cumulative_expansion模型性能")
    print("=" * 60)
    
    try:
        # 1. 加载和处理数据
        print("\n1. 加载和处理数据...")
        processor = DataProcessor(config)
        data = processor.load_data()
        processed_data = processor.process_data(data)
        
        print(f"数据形状: {processed_data.shape}")
        print(f"cumulative_expansion列是否存在: {'cumulative_expansion' in processed_data.columns}")
        
        if 'cumulative_expansion' not in processed_data.columns:
            print("错误：cumulative_expansion列不存在于数据中")
            return
        
        # 2. 检查cumulative_expansion的基本统计信息
        print("\n2. cumulative_expansion基本统计信息:")
        cumulative_stats = processed_data['cumulative_expansion'].describe()
        print(cumulative_stats)
        
        # 3. 运行XGBoost分析
        print("\n3. 运行XGBoost分析...")
        analyzer = ModelAnalyzer(config)
        
        # 分析cumulative_expansion
        result = analyzer.run_xgboost_analysis(
            data=processed_data,
            target_variable='cumulative_expansion'
        )
        
        # 4. 显示结果
        print("\n4. 模型性能结果:")
        performance = result['model_performance']
        
        print(f"训练集 R²: {performance['train_r2']:.4f}")
        print(f"测试集 R²: {performance['test_r2']:.4f}")
        print(f"交叉验证 R²: {performance['cv_r2_mean']:.4f} (±{performance['cv_r2_std']:.4f})")
        print(f"训练集 RMSE: {performance['train_rmse']:.4f}")
        print(f"测试集 RMSE: {performance['test_rmse']:.4f}")
        print(f"过拟合程度: {performance['overfitting_score']:.4f}")
        
        # 5. 判断是否存在数据泄露
        print("\n5. 数据泄露检查:")
        test_r2 = performance['test_r2']
        
        if test_r2 > 0.95:
            print(f"⚠️  警告：测试集R²过高 ({test_r2:.4f})，可能存在数据泄露！")
            return False
        elif test_r2 > 0.8:
            print(f"⚠️  注意：测试集R²较高 ({test_r2:.4f})，需要进一步检查")
            return True
        else:
            print(f"✅ 正常：测试集R²在合理范围 ({test_r2:.4f})，数据泄露问题已解决")
            return True
            
    except Exception as e:
        print(f"错误：{e}")
        import traceback
        traceback.print_exc()
        return False

if __name__ == "__main__":
    success = test_cumulative_expansion_performance()
    
    if success:
        print("\n✅ 测试完成：cumulative_expansion模型性能正常")
    else:
        print("\n❌ 测试失败：cumulative_expansion模型仍存在问题")