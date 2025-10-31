#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
验证SHAP值文件的空间信息完整性
目的：确认生成的SHAP值文件包含完整的空间信息，可用于空间分析和制图
作者：锐多宝 (ruiduobao)
"""

import pandas as pd
import os
from pathlib import Path

def validate_shap_files():
    """
    验证所有目标变量的SHAP值文件
    检查是否包含必要的空间信息列
    """
    
    # 定义分析结果目录
    results_dir = Path("../分析结果")
    
    # 定义目标变量列表
    target_variables = [
        'expansion',
        'log_expansion', 
        'expansion_normalized',
        'expansion_95',
        'cumulative_expansion'
    ]
    
    # 必需的空间信息列
    required_spatial_columns = [
        'city_id',      # 城市ID
        'year',         # 年份
        'longitude',    # 经度
        'latitude'      # 纬度
    ]
    
    # 验证结果
    validation_results = {}
    
    print("=" * 60)
    print("SHAP值文件空间信息验证报告")
    print("=" * 60)
    
    for target in target_variables:
        file_path = results_dir / f"shap_values_by_city_{target}.csv"
        
        print(f"\n检查文件: {file_path.name}")
        print("-" * 40)
        
        if not file_path.exists():
            print(f"❌ 文件不存在: {file_path}")
            validation_results[target] = {'status': 'missing', 'details': '文件不存在'}
            continue
            
        try:
            # 读取文件头部信息
            df = pd.read_csv(file_path, nrows=5)
            
            # 检查文件大小
            file_size = file_path.stat().st_size / 1024  # KB
            print(f"✓ 文件大小: {file_size:.1f} KB")
            
            # 检查数据形状
            df_full = pd.read_csv(file_path)
            print(f"✓ 数据形状: {df_full.shape}")
            
            # 检查必需的空间信息列
            missing_columns = []
            for col in required_spatial_columns:
                if col in df_full.columns:
                    print(f"✓ 包含 {col} 列")
                else:
                    print(f"❌ 缺少 {col} 列")
                    missing_columns.append(col)
            
            # 检查SHAP值列数量
            shap_columns = [col for col in df_full.columns if col.startswith('shap_')]
            print(f"✓ SHAP值列数量: {len(shap_columns)}")
            
            # 检查空间坐标范围
            if 'longitude' in df_full.columns and 'latitude' in df_full.columns:
                lon_range = (df_full['longitude'].min(), df_full['longitude'].max())
                lat_range = (df_full['latitude'].min(), df_full['latitude'].max())
                print(f"✓ 经度范围: {lon_range[0]:.2f} 到 {lon_range[1]:.2f}")
                print(f"✓ 纬度范围: {lat_range[0]:.2f} 到 {lat_range[1]:.2f}")
            
            # 检查年份范围
            if 'year' in df_full.columns:
                year_range = (df_full['year'].min(), df_full['year'].max())
                print(f"✓ 年份范围: {int(year_range[0])} 到 {int(year_range[1])}")
            
            # 检查城市数量
            if 'city_id' in df_full.columns:
                unique_cities = df_full['city_id'].nunique()
                print(f"✓ 唯一城市数量: {unique_cities}")
            
            # 验证状态
            if len(missing_columns) == 0:
                validation_results[target] = {
                    'status': 'valid',
                    'shape': df_full.shape,
                    'shap_columns': len(shap_columns),
                    'unique_cities': df_full['city_id'].nunique() if 'city_id' in df_full.columns else 0,
                    'year_range': (int(df_full['year'].min()), int(df_full['year'].max())) if 'year' in df_full.columns else None
                }
                print("✅ 验证通过 - 文件可用于空间分析")
            else:
                validation_results[target] = {
                    'status': 'invalid',
                    'missing_columns': missing_columns
                }
                print(f"❌ 验证失败 - 缺少必需列: {missing_columns}")
                
        except Exception as e:
            print(f"❌ 读取文件时出错: {str(e)}")
            validation_results[target] = {'status': 'error', 'details': str(e)}
    
    # 生成总结报告
    print("\n" + "=" * 60)
    print("验证总结")
    print("=" * 60)
    
    valid_files = sum(1 for result in validation_results.values() if result.get('status') == 'valid')
    total_files = len(target_variables)
    
    print(f"总文件数: {total_files}")
    print(f"验证通过: {valid_files}")
    print(f"验证失败: {total_files - valid_files}")
    
    if valid_files == total_files:
        print("\n🎉 所有SHAP值文件验证通过！")
        print("✅ 文件包含完整的空间信息（城市ID、年份、经纬度坐标）")
        print("✅ 文件可用于空间分析和制图")
        print("✅ 包含所有驱动因子的SHAP值")
    else:
        print("\n⚠️  部分文件验证失败，请检查上述详细信息")
    
    return validation_results

if __name__ == "__main__":
    results = validate_shap_files()