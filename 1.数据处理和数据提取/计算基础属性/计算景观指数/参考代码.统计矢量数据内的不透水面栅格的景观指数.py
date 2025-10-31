#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
统计矢量数据内的不透水面栅格的分离度指数 (Division Index)
用于衡量城市不透水面的空间聚集/分散程度
适合大规模城市比较分析
"""

import numpy as np
import pandas as pd
import geopandas as gpd
import rasterio
from rasterio.mask import mask
import warnings
import time
from tqdm import tqdm
from skimage import measure

warnings.filterwarnings('ignore')

def calculate_division_index(binary_array):
    """
    计算分离度指数 (Division Index)
    DIVISION = 1 - Σ(ai/A)²
    其中 ai 是第i个斑块的面积，A 是总不透水面面积
    
    返回值范围: 0-1
    - 0: 完全聚集 (单一连通区域) → 紧凑型城市
    - 1: 完全分散 (高度破碎化) → 蔓延型城市
    
    优点: 
    - 高区分度，能很好区分不同聚集程度
    - 直观理解，值越小越聚集
    - 专门适合城市空间格局分析
    """
    if binary_array.sum() == 0:
        return 0.0  # 没有不透水面
    
    # 标记连通分量 (8连通，考虑对角相邻)
    labeled_array = measure.label(binary_array, connectivity=2)
    props = measure.regionprops(labeled_array)
    
    if len(props) == 0:
        return 0.0
    
    total_impervious_area = binary_array.sum()
    
    if total_impervious_area == 0:
        return 0.0
    
    # 计算各斑块面积比例的平方和
    sum_area_ratio_squared = 0
    for prop in props:
        patch_area = prop.area
        area_ratio = patch_area / total_impervious_area
        sum_area_ratio_squared += area_ratio ** 2
    
    # 分离度指数
    division = 1 - sum_area_ratio_squared
    
    return division

def calculate_patch_statistics(binary_array, pixel_size=1):
    """
    计算斑块统计信息
    """
    if binary_array.sum() == 0:
        return {
            'num_patches': 0,
            'largest_patch_ratio': 0.0,
            'avg_patch_size_km2': 0.0,
            'patch_density_per_km2': 0.0
        }
    
    # 标记连通分量
    labeled_array = measure.label(binary_array, connectivity=2)
    props = measure.regionprops(labeled_array)
    
    num_patches = len(props)
    total_impervious = binary_array.sum()
    total_area_km2 = binary_array.size * pixel_size * pixel_size / 1e6
    
    if num_patches == 0:
        return {
            'num_patches': 0,
            'largest_patch_ratio': 0.0,
            'avg_patch_size_km2': 0.0,
            'patch_density_per_km2': 0.0
        }
    
    # 最大斑块比例
    largest_patch_size = max(prop.area for prop in props)
    largest_patch_ratio = largest_patch_size / total_impervious
    
    # 平均斑块大小
    avg_patch_size_pixels = total_impervious / num_patches
    avg_patch_size_km2 = avg_patch_size_pixels * pixel_size * pixel_size / 1e6
    
    # 斑块密度 (每平方公里斑块数)
    patch_density = num_patches / total_area_km2 if total_area_km2 > 0 else 0
    
    return {
        'num_patches': num_patches,
        'largest_patch_ratio': largest_patch_ratio,
        'avg_patch_size_km2': avg_patch_size_km2,
        'patch_density_per_km2': patch_density
    }

def classify_urban_pattern(division_index, largest_patch_ratio, patch_density):
    """
    基于分离度指数和其他指标分类城市发展模式
    """
    if division_index <= 0.2 and largest_patch_ratio > 0.7:
        return "高度紧凑型"  # 低分离度 + 主导性大斑块
    elif division_index <= 0.4:
        return "紧凑型"      # 低-中等分离度
    elif division_index <= 0.7:
        return "中等聚集型"  # 中等分离度
    elif division_index <= 0.85:
        return "分散型"      # 高分离度
    else:
        return "高度分散型"  # 极高分离度，高度破碎化

def process_cities_division_index():
    """
    主处理函数：计算每个城市的不透水面分离度指数
    优化版本，适合处理大量城市数据
    """
    # 文件路径
    vector_path = r"F:\BaiduSyncdisk\论文\非洲城市发展和驱动力分析\数据\处理结果\要素提取值_2025.05.21\不透水面统计_添加上了DEM_统计夜光_添加上经纬度信息_海洋距离\cities_with_dem_ntl_coords_ocean_distance.shp"
    raster_path = r"F:\BaiduSyncdisk\论文\非洲城市发展和驱动力分析\数据\GISA_不透水面\逐年GISA\GISA_Africa_2021_binary.tif"
    
    # 输出路径
    output_path = "城市不透水面分离度指数统计结果.csv"
    
    print("=" * 70)
    print("城市不透水面分离度指数 (Division Index) 计算")
    print("=" * 70)
    print("指数含义:")
    print("• Division Index = 0:    高度聚集 (紧凑型城市)")
    print("• Division Index = 0.2:  紧凑型") 
    print("• Division Index = 0.4:  中等聚集型")
    print("• Division Index = 0.7:  分散型")
    print("• Division Index = 0.85+: 高度分散型 (蔓延型城市)")
    print("=" * 70)
    print(f"矢量文件: {vector_path}")
    print(f"栅格文件: {raster_path}")
    print(f"输出文件: {output_path}")
    
    # 读取矢量数据
    print("\n正在读取矢量数据...")
    cities_gdf = gpd.read_file(vector_path)
    total_cities = len(cities_gdf)
    print(f"共有 {total_cities:,} 个城市待处理")
    
    # 打开栅格数据
    print("正在打开栅格数据...")
    with rasterio.open(raster_path) as src:
        raster_crs = src.crs
        pixel_size = abs(src.transform[0])  # 像元大小（米）
        print(f"栅格分辨率: {pixel_size} 米")
        print(f"栅格坐标系: {raster_crs}")
        
        # 确保矢量和栅格坐标系一致
        if cities_gdf.crs != raster_crs:
            print(f"正在转换坐标系: {cities_gdf.crs} -> {raster_crs}")
            cities_gdf = cities_gdf.to_crs(raster_crs)
        
        results = []
        failed_count = 0
        start_time = time.time()
        
        # 使用进度条处理每个城市
        print(f"\n开始处理 {total_cities:,} 个城市...")
        
        for idx, city in tqdm(cities_gdf.iterrows(), total=total_cities, desc="处理城市"):
            try:
                # 获取城市几何
                geometry = [city.geometry]
                
                # 裁剪栅格
                masked_array, masked_transform = mask(src, geometry, crop=True, filled=False)
                
                # 获取第一个波段
                if masked_array.ndim == 3:
                    impervious_data = masked_array[0]
                else:
                    impervious_data = masked_array
                
                # 处理掩膜数据
                if hasattr(impervious_data, 'mask'):
                    valid_data = ~impervious_data.mask
                    impervious_values = impervious_data.data
                else:
                    valid_data = ~np.isnan(impervious_data)
                    impervious_values = impervious_data
                
                # 只保留有效区域
                impervious_values = np.where(valid_data, impervious_values, 0)
                
                # 转换为二进制（假设不透水面值 > 0）
                binary_impervious = (impervious_values > 0).astype(int)
                
                # 基本统计信息
                total_pixels = binary_impervious.size
                impervious_pixels = int(binary_impervious.sum())
                impervious_ratio = impervious_pixels / total_pixels if total_pixels > 0 else 0
                impervious_area_km2 = impervious_pixels * pixel_size * pixel_size / 1e6
                
                if impervious_pixels > 0:
                    # 计算分离度指数
                    division_index = calculate_division_index(binary_impervious)
                    
                    # 计算斑块统计
                    patch_stats = calculate_patch_statistics(binary_impervious, pixel_size)
                    
                    # 分类城市发展模式
                    urban_pattern = classify_urban_pattern(
                        division_index, 
                        patch_stats['largest_patch_ratio'], 
                        patch_stats['patch_density_per_km2']
                    )
                else:
                    # 无不透水面的情况
                    division_index = 0.0
                    patch_stats = {
                        'num_patches': 0,
                        'largest_patch_ratio': 0.0,
                        'avg_patch_size_km2': 0.0,
                        'patch_density_per_km2': 0.0
                    }
                    urban_pattern = "无建成区"
                
                # 构建结果记录
                result = {'city_index': idx}
                
                # 添加原有属性（排除几何列）
                for col in cities_gdf.columns:
                    if col != 'geometry':
                        result[col] = city[col]
                
                # 添加计算结果
                result.update({
                    'division_index': division_index,
                    'impervious_ratio': impervious_ratio,
                    'impervious_pixels': impervious_pixels,
                    'total_pixels': total_pixels,
                    'impervious_area_km2': impervious_area_km2,
                    'urban_pattern': urban_pattern
                })
                
                # 添加斑块统计
                result.update(patch_stats)
                
                results.append(result)
                
            except Exception as e:
                failed_count += 1
                print(f"\n警告: 处理第 {idx+1} 个城市时出错: {str(e)}")
                continue
        
        # 计算处理时间
        end_time = time.time()
        processing_time = end_time - start_time
        
        print(f"\n处理完成!")
        print(f"成功处理: {len(results):,} 个城市")
        print(f"失败数量: {failed_count:,} 个城市")
        print(f"总用时: {processing_time:.2f} 秒")
        print(f"平均每个城市: {processing_time/total_cities:.3f} 秒")
    
    # 保存结果
    print(f"\n正在保存结果到: {output_path}")
    results_df = pd.DataFrame(results)
    results_df.to_csv(output_path, index=False, encoding='utf-8-sig')
    
    # 显示统计摘要
    print("\n" + "=" * 70)
    print("分离度指数统计摘要 (Division Index)")
    print("=" * 70)
    
    if len(results_df) > 0:
        division_stats = results_df['division_index'].describe()
        print(f"样本数量: {len(results_df):,}")
        print(f"平均值: {division_stats['mean']:.4f}")
        print(f"标准差: {division_stats['std']:.4f}")
        print(f"最小值: {division_stats['min']:.4f}")
        print(f"25%分位: {division_stats['25%']:.4f}")
        print(f"中位数: {division_stats['50%']:.4f}")
        print(f"75%分位: {division_stats['75%']:.4f}")
        print(f"最大值: {division_stats['max']:.4f}")
        
        # 基于数据分布的分类统计
        q25 = division_stats['25%']
        q50 = division_stats['50%']
        q75 = division_stats['75%']
        
        print(f"\n基于数据分布的城市分类 (四分位数法):")
        high_compact = (results_df['division_index'] <= q25).sum()
        medium_compact = ((results_df['division_index'] > q25) & 
                         (results_df['division_index'] <= q50)).sum()
        medium_dispersed = ((results_df['division_index'] > q50) & 
                           (results_df['division_index'] <= q75)).sum()
        high_dispersed = (results_df['division_index'] > q75).sum()
        
        print(f"高度紧凑 (<={q25:.3f}):   {high_compact:,} 个城市 ({high_compact/len(results_df)*100:.1f}%)")
        print(f"中等紧凑 ({q25:.3f}-{q50:.3f}):  {medium_compact:,} 个城市 ({medium_compact/len(results_df)*100:.1f}%)")
        print(f"中等分散 ({q50:.3f}-{q75:.3f}):  {medium_dispersed:,} 个城市 ({medium_dispersed/len(results_df)*100:.1f}%)")
        print(f"高度分散 (>{q75:.3f}):   {high_dispersed:,} 个城市 ({high_dispersed/len(results_df)*100:.1f}%)")
        
        # 理论分类统计
        print(f"\n基于理论阈值的城市发展模式分类:")
        pattern_counts = results_df['urban_pattern'].value_counts()
        for pattern, count in pattern_counts.items():
            percentage = count / len(results_df) * 100
            print(f"{pattern}: {count:,} 个城市 ({percentage:.1f}%)")
        
        # 斑块统计
        print(f"\n斑块特征统计:")
        print(f"平均斑块数量: {results_df['num_patches'].mean():.1f}")
        print(f"平均最大斑块比例: {results_df['largest_patch_ratio'].mean():.3f}")
        print(f"平均斑块密度: {results_df['patch_density_per_km2'].mean():.1f} 个/km²")
        
        # 不透水面比例统计
        print(f"\n不透水面比例统计:")
        impervious_stats = results_df['impervious_ratio'].describe()
        print(f"平均不透水面比例: {impervious_stats['mean']:.3f}")
        print(f"不透水面比例标准差: {impervious_stats['std']:.3f}")
        
        # 分离度与不透水面比例的关系分析
        print(f"\n分离度与不透水面比例关系:")
        correlation = results_df['division_index'].corr(results_df['impervious_ratio'])
        print(f"相关系数: {correlation:.3f}")
        if abs(correlation) < 0.3:
            print("→ 分离度指数基本不受不透水面比例影响，区分度良好")
        elif correlation > 0.3:
            print("→ 不透水面比例越高，分离度越高（越分散）")
        else:
            print("→ 不透水面比例越高，分离度越低（越聚集）")
        
    print("\n处理完成！")
    print("\n指数解读说明:")
    print("• Division Index 是判断城市聚集/分散的最佳单一指标")
    print("• 值越小表示越聚集（紧凑型城市发展）") 
    print("• 值越大表示越分散（蔓延型城市发展）")
    print("• 该指数不受不透水面比例影响，具有良好的区分度")
    print("• 建议使用四分位数分类法进行城市类型划分")
    
    return results_df

if __name__ == "__main__":
    # 运行主函数
    results = process_cities_division_index()
    print(f"\n结果已保存，共处理 {len(results):,} 个城市")