#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
城市SHAP重要性分析脚本 - 增强版
目的：从city_shap_importance_20250812_221916.csv文件中提取每个城市的最重要和第二重要的驱动要素
输出：包含5列的CSV文件 - old_fid、最重要要素、重要性值、第二重要要素、第二重要性值
作者：锐多宝 (ruiduobao)
日期：2025年1月
"""

import pandas as pd
import numpy as np
import os
from datetime import datetime

def analyze_city_importance_enhanced():
    """
    分析每个城市的最重要和第二重要驱动要素，以及按分组的重要性分析
    """
    # 设置输入和输出路径
    input_file = r"F:\\BaiduSyncdisk\\论文\\非洲城市发展和驱动力分析\\代码\\基于GISA不透水面分析_2025.07.16\\4.驱动力分析\\简化版代码驱动\\输出结果\\city_shap_importance_20250813_114105.csv"
    output_file = r"F:\BaiduSyncdisk\论文\非洲城市发展和驱动力分析\代码\基于GISA不透水面分析_2025.07.16\4.驱动力分析\简化版代码驱动\输出结果/city_most_important_enhanced_with_groups_20250813_114105.csv"
    
    # 定义驱动要素分组
    factor_groups = {
        '地形因子': ['DEM_MEAN', 'SLOPE_MEAN', 'ASPECT_MEA', 'DEM_std'],
        '区位因子': ['longitude', 'latitude', 'ocean_distance_km', 'RIVER_DISTANCE_KM_MULTIPOINT'],
        '气候因子': ['TEMP_MEAN', 'PRECIP_MEAN', 'SOLAR_RADIATION_MEAN'],
        '制度环境因子': ['COUNTRY_ISO', 'FORMER_COLONIAL_POWER', 'is_capital'],
        '人口社会因子': ['landscan_sum','NTL']
    }
    
    print(f"开始处理文件: {input_file}")
    print(f"输出文件: {output_file}")
    
    try:
        # 读取CSV文件
        df = pd.read_csv(input_file)
        print(f"成功读取数据，共 {len(df)} 行")
        
        # 获取所有重要性列（以_importance结尾的列），排除total列
        importance_columns = [col for col in df.columns if col.endswith('_importance')]
        # 排除total_importance列（如果存在）
        importance_columns = [col for col in importance_columns if not col.startswith('total')]
        print(f"找到 {len(importance_columns)} 个重要性特征列（已排除total列）")
        
        # 创建结果列表
        results = []
        
        # 遍历每一行数据
        for index, row in df.iterrows():
            if index % 1000 == 0:  # 每1000行打印一次进度
                print(f"处理进度: {index}/{len(df)} ({index/len(df)*100:.1f}%)")
            
            # 获取当前行的old_fid
            old_fid = row['old_fid']
            
            # 提取所有重要性值（取绝对值）
            importance_values = {}
            for col in importance_columns:
                feature_name = col.replace('_importance', '')  # 移除_importance后缀得到特征名
                importance_value = abs(row[col])  # 取绝对值
                importance_values[feature_name] = importance_value
            
            # 按重要性值降序排序
            sorted_features = sorted(importance_values.items(), key=lambda x: x[1], reverse=True)
            
            # 获取最重要和第二重要的特征
            most_important_feature = sorted_features[0][0]
            most_important_value = sorted_features[0][1]
            
            # 检查是否有第二重要的特征
            if len(sorted_features) > 1:
                second_most_important_feature = sorted_features[1][0]
                second_most_important_value = sorted_features[1][1]
            else:
                second_most_important_feature = "无"
                second_most_important_value = 0.0
            
            # 计算各分组的重要性总和
            group_importance = {}
            for group_name, group_features in factor_groups.items():
                # 计算该分组中所有特征的重要性总和
                group_sum = 0
                for feature in group_features:
                    if feature in importance_values:
                        group_sum += importance_values[feature]
                group_importance[group_name] = group_sum
            
            # 按分组重要性排序
            sorted_groups = sorted(group_importance.items(), key=lambda x: x[1], reverse=True)
            
            # 获取最重要和第二重要的分组
            most_important_group = sorted_groups[0][0] if sorted_groups else None
            most_important_group_value = sorted_groups[0][1] if sorted_groups else 0
            
            second_most_important_group = sorted_groups[1][0] if len(sorted_groups) > 1 else None
            second_most_important_group_value = sorted_groups[1][1] if len(sorted_groups) > 1 else 0
            
            # 添加到结果列表
            results.append({
                'old_fid': old_fid,
                'most_important_feature': most_important_feature,
                'importance_value': most_important_value,
                'second_most_important_feature': second_most_important_feature,
                'second_importance_value': second_most_important_value,
                'most_important_group': most_important_group,
                'most_important_group_value': most_important_group_value,
                'second_most_important_group': second_most_important_group,
                'second_most_important_group_value': second_most_important_group_value
            })
        
        # 转换为DataFrame
        result_df = pd.DataFrame(results)
        
        # 保存结果
        result_df.to_csv(output_file, index=False, encoding='utf-8-sig')
        print(f"\n结果已保存到: {output_file}")
        print(f"共处理 {len(result_df)} 个城市")
        
        # 统计最重要特征的分布
        print("\n=== 最重要特征分布统计 ===")
        most_important_counts = result_df['most_important_feature'].value_counts()
        for feature, count in most_important_counts.head(10).items():
            print(f"{feature}: {count} 个城市 ({count/len(result_df)*100:.1f}%)")
        
        # 统计第二重要特征的分布
        print("\n=== 第二重要特征分布统计 ===")
        second_important_counts = result_df['second_most_important_feature'].value_counts()
        for feature, count in second_important_counts.head(10).items():
            print(f"{feature}: {count} 个城市 ({count/len(result_df)*100:.1f}%)")
        
        # 统计最重要分组的分布
        print("\n=== 最重要分组分布统计 ===")
        most_important_group_counts = result_df['most_important_group'].value_counts()
        for group, count in most_important_group_counts.items():
            print(f"{group}: {count} 个城市 ({count/len(result_df)*100:.1f}%)")
        
        # 统计第二重要分组的分布
        print("\n=== 第二重要分组分布统计 ===")
        second_important_group_counts = result_df['second_most_important_group'].value_counts()
        for group, count in second_important_group_counts.items():
            print(f"{group}: {count} 个城市 ({count/len(result_df)*100:.1f}%)")
        
        # 显示前几行结果作为示例
        print("\n=== 前5行结果示例 ===")
        print(result_df.head())
        
        return result_df
        
    except FileNotFoundError:
        print(f"错误：找不到输入文件 {input_file}")
        return None
    except Exception as e:
        print(f"处理过程中发生错误: {str(e)}")
        return None

def main():
    """
    主函数
    """
    print("=" * 60)
    print("城市SHAP重要性分析脚本 - 增强版")
    print("提取每个城市的最重要和第二重要驱动要素")
    print("=" * 60)
    
    # 记录开始时间
    start_time = datetime.now()
    print(f"开始时间: {start_time.strftime('%Y-%m-%d %H:%M:%S')}")
    
    # 执行分析
    result = analyze_city_importance_enhanced()
    
    # 记录结束时间
    end_time = datetime.now()
    duration = end_time - start_time
    print(f"\n结束时间: {end_time.strftime('%Y-%m-%d %H:%M:%S')}")
    print(f"总耗时: {duration.total_seconds():.2f} 秒")
    
    if result is not None:
        print("\n✅ 分析完成！")
        print("输出文件包含以下列：")
        print("- old_fid: 城市ID")
        print("- most_important_feature: 最重要要素名称")
        print("- importance_value: 最重要要素的重要性值")
        print("- second_most_important_feature: 第二重要要素名称")
        print("- second_importance_value: 第二重要要素的重要性值")
    else:
        print("\n❌ 分析失败！")

if __name__ == "__main__":
    main()