#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
调试特征选择逻辑
检查哪些特征被用于cumulative_expansion模型训练
"""

import sys
import pandas as pd
import numpy as np
from pathlib import Path

# 添加当前目录到路径
sys.path.append(str(Path(__file__).parent))

from config import config
from data_processor import DataProcessor

def debug_feature_selection():
    """调试特征选择逻辑"""
    print("=" * 60)
    print("调试cumulative_expansion的特征选择")
    print("=" * 60)
    
    try:
        # 1. 加载和处理数据
        print("\n1. 加载和处理数据...")
        processor = DataProcessor(config)
        data = processor.load_data()
        processed_data = processor.process_data(data)
        
        print(f"数据形状: {processed_data.shape}")
        
        # 2. 模拟ModelAnalyzer中的特征选择逻辑
        print("\n2. 模拟特征选择逻辑...")
        target_variable = 'cumulative_expansion'
        
        # 检查目标变量是否存在
        if target_variable not in processed_data.columns:
            print(f"错误：目标变量 {target_variable} 不存在于数据中")
            return
        
        # 准备特征和目标变量
        y = processed_data[target_variable].copy()
        
        # 排除不需要的列
        exclude_cols = [target_variable]
        
        # 自动排除非数值列和ID列
        exclude_cols.extend(['city_id', 'year', 'time_id'])
        
        # 排除所有可能导致数据泄露的expansion相关变量
        expansion_related_cols = [
            'expansion', 'log_expansion', 'expansion_normalized', 
            'expansion_95', 'cumulative_expansion', 'expansion_rate',
            'normalized_expansion'
        ]
        exclude_cols.extend(expansion_related_cols)
        
        # 排除当年的不透水面像素数据（这些是目标变量的直接来源）
        current_year_imperv_cols = [col for col in processed_data.columns 
                                   if 'Imperv_Pixels' in col and any(year in col for year in ['2020', '2019', '2018', '2017', '2016', '2015'])]
        exclude_cols.extend(current_year_imperv_cols)
        
        # 排除其他可能的目标变量相关特征
        other_target_cols = [col for col in processed_data.columns 
                           if any(keyword in col.lower() for keyword in ['expansion', 'growth', 'change', 'delta'])]
        exclude_cols.extend(other_target_cols)
        
        # 去重
        exclude_cols = list(set(exclude_cols))
        
        print(f"\n3. 排除的列数量: {len(exclude_cols)}")
        print("排除的列（前20个）:")
        for i, col in enumerate(exclude_cols[:20]):
            print(f"  {i+1}. {col}")
        if len(exclude_cols) > 20:
            print(f"  ... 还有 {len(exclude_cols) - 20} 个")
        
        # 选择数值特征
        numeric_columns = processed_data.select_dtypes(include=[np.number]).columns
        feature_columns = [col for col in numeric_columns if col not in exclude_cols]
        
        print(f"\n4. 数值列总数: {len(numeric_columns)}")
        print(f"   最终特征数量: {len(feature_columns)}")
        
        # 检查是否有可疑的特征
        print("\n5. 检查可疑特征:")
        suspicious_features = []
        
        for col in feature_columns:
            # 检查是否包含expansion相关关键词
            if any(keyword in col.lower() for keyword in ['expansion', 'growth', 'imperv_pixels', 'cumulative']):
                suspicious_features.append(col)
        
        if suspicious_features:
            print(f"发现 {len(suspicious_features)} 个可疑特征:")
            for i, col in enumerate(suspicious_features):
                print(f"  {i+1}. {col}")
        else:
            print("未发现明显的可疑特征")
        
        # 6. 检查与目标变量的相关性
        print("\n6. 检查与目标变量的高相关性特征:")
        X = processed_data[feature_columns].copy()
        
        # 处理无穷大值和NaN
        X = X.replace([np.inf, -np.inf], np.nan)
        X = X.fillna(X.median())
        
        # 计算相关性
        correlations = []
        for col in feature_columns:
            try:
                corr = np.corrcoef(X[col], y)[0, 1]
                if not np.isnan(corr):
                    correlations.append((col, abs(corr)))
            except:
                pass
        
        # 按相关性排序
        correlations.sort(key=lambda x: x[1], reverse=True)
        
        print("前10个高相关性特征:")
        for i, (col, corr) in enumerate(correlations[:10]):
            print(f"  {i+1}. {col}: {corr:.4f}")
            
        # 检查是否有异常高的相关性
        high_corr_features = [col for col, corr in correlations if corr > 0.9]
        if high_corr_features:
            print(f"\n⚠️  发现 {len(high_corr_features)} 个异常高相关性特征 (>0.9):")
            for col in high_corr_features:
                corr = next(c for f, c in correlations if f == col)
                print(f"  - {col}: {corr:.4f}")
        
        return len(high_corr_features) == 0
            
    except Exception as e:
        print(f"错误：{e}")
        import traceback
        traceback.print_exc()
        return False

if __name__ == "__main__":
    success = debug_feature_selection()
    
    if success:
        print("\n✅ 特征选择正常，无明显数据泄露源")
    else:
        print("\n❌ 发现潜在的数据泄露源")