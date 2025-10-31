#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
生成空间分布组合图
2×2布局，展示人口密度、年份趋势、夜间灯光、降水量4个最重要驱动因子
"""

import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import numpy as np
from pathlib import Path
import geopandas as gpd
from matplotlib.colors import LinearSegmentedColormap
import matplotlib.patches as mpatches

# 设置中文字体
plt.rcParams['font.sans-serif'] = ['SimHei', 'DejaVu Sans']
plt.rcParams['axes.unicode_minus'] = False

def load_shap_data():
    """加载SHAP值数据"""
    try:
        # 查找SHAP值文件
        shap_file = Path('../分析结果/shap_values_by_city_cumulative_expansion.csv')
        if not shap_file.exists():
            # 尝试其他目标变量的SHAP文件
            alternative_files = [
                '../分析结果/shap_values_by_city_expansion_normalized.csv',
                '../分析结果/shap_values_by_city_expansion.csv',
                '../分析结果/shap_values_by_city_log_expansion.csv'
            ]
            
            for alt_file in alternative_files:
                alt_path = Path(alt_file)
                if alt_path.exists():
                    shap_file = alt_path
                    break
            else:
                print("未找到任何SHAP值文件")
                return None
            
        print(f"加载SHAP值文件: {shap_file}")
        
        df = pd.read_csv(shap_file)
        print(f"SHAP数据形状: {df.shape}")
        print(f"列名: {df.columns.tolist()[:10]}...")  # 只显示前10个列名
        return df
        
    except Exception as e:
        print(f"加载SHAP数据时出错: {e}")
        return None

def load_africa_shapefile():
    """加载非洲国家矢量数据"""
    try:
        shapefile_path = Path('F:/BaiduSyncdisk/论文/非洲城市发展和驱动力分析/数据/区划数据/gadm_410-levels/非洲国家区域矢量.shp')
        if not shapefile_path.exists():
            print(f"矢量文件不存在: {shapefile_path}")
            return None
            
        africa_gdf = gpd.read_file(shapefile_path)
        print(f"成功加载非洲矢量数据，形状: {africa_gdf.shape}")
        return africa_gdf
        
    except Exception as e:
        print(f"加载非洲矢量数据时出错: {e}")
        return None

def create_spatial_distribution_plot(shap_df, africa_gdf):
    """创建空间分布组合图"""
    try:
        # 选择4个最重要的驱动因子
        # 根据特征重要性分析结果选择（使用SHAP列名）
        factors = {
            'shap_landscan_sum': '人口密度',
            'shap_year_trend': '年份趋势', 
            'shap_NTL': '夜间灯光',
            'shap_PRECIP_MEAN': '降水量'
        }
        
        # 检查列是否存在
        available_factors = {}
        for factor, name in factors.items():
            if factor in shap_df.columns:
                available_factors[factor] = name
            else:
                print(f"警告: 列 {factor} 不存在")
        
        if len(available_factors) < 4:
            print(f"可用因子数量不足: {len(available_factors)}")
            print(f"可用列: {shap_df.columns.tolist()}")
            return None
        
        # 创建2×2子图
        fig, axes = plt.subplots(2, 2, figsize=(16, 12))
        fig.suptitle('主要驱动因子空间分布图\n(基于累积扩张量模型SHAP值)', 
                    fontsize=16, fontweight='bold', y=0.95)
        
        # 扁平化axes数组以便迭代
        axes_flat = axes.flatten()
        
        # 为每个因子创建子图
        for i, (factor, name) in enumerate(available_factors.items()):
            if i >= 4:  # 只处理前4个
                break
                
            ax = axes_flat[i]
            
            # 绘制非洲国家边界
            africa_gdf.plot(ax=ax, color='lightgray', edgecolor='white', linewidth=0.5)
            
            # 创建散点图
            if 'longitude' in shap_df.columns and 'latitude' in shap_df.columns:
                # 获取SHAP值
                shap_values = shap_df[factor]
                
                # 创建颜色映射
                # 使用红蓝色调：负值为蓝色，正值为红色
                vmin, vmax = shap_values.quantile([0.05, 0.95])  # 使用5%-95%分位数避免极值影响
                norm_max = max(abs(vmin), abs(vmax))
                
                scatter = ax.scatter(shap_df['longitude'], shap_df['latitude'], 
                                   c=shap_values, cmap='RdBu_r', 
                                   s=0.5, alpha=0.6, 
                                   vmin=-norm_max, vmax=norm_max)
                
                # 添加颜色条
                cbar = plt.colorbar(scatter, ax=ax, shrink=0.8, aspect=20)
                cbar.set_label('SHAP值', fontsize=10)
                cbar.ax.tick_params(labelsize=8)
                
            else:
                print(f"警告: 缺少经纬度列")
                ax.text(0.5, 0.5, f'缺少坐标数据\n{name}', 
                       ha='center', va='center', transform=ax.transAxes)
            
            # 设置标题和标签
            ax.set_title(f'{name}\n({factor})', fontsize=12, fontweight='bold')
            ax.set_xlabel('经度', fontsize=10)
            ax.set_ylabel('纬度', fontsize=10)
            
            # 设置坐标轴范围（非洲大陆）
            ax.set_xlim(-20, 55)
            ax.set_ylim(-35, 40)
            
            # 美化坐标轴
            ax.tick_params(labelsize=8)
            ax.grid(True, alpha=0.3, linestyle='--')
        
        # 调整布局
        plt.tight_layout()
        
        # 添加总体说明
        fig.text(0.5, 0.02, 
                '注：红色表示正向影响（促进城市扩张），蓝色表示负向影响（抑制城市扩张）',
                ha='center', fontsize=10, style='italic')
        
        # 保存图片
        output_dir = Path('outputs/figures')
        output_dir.mkdir(parents=True, exist_ok=True)
        
        # 保存为高质量图片
        output_file = output_dir / 'spatial_distribution_combined.png'
        plt.savefig(output_file, dpi=300, bbox_inches='tight', 
                   facecolor='white', edgecolor='none')
        
        # 同时保存为PDF格式
        pdf_file = output_dir / 'spatial_distribution_combined.pdf'
        plt.savefig(pdf_file, bbox_inches='tight', 
                   facecolor='white', edgecolor='none')
        
        print(f"空间分布组合图已保存:")
        print(f"  PNG: {output_file}")
        print(f"  PDF: {pdf_file}")
        
        plt.show()
        return output_file
        
    except Exception as e:
        print(f"创建空间分布图时出错: {e}")
        import traceback
        traceback.print_exc()
        return None

def print_spatial_summary(shap_df):
    """打印空间数据摘要"""
    try:
        print("\n=" * 60)
        print("空间分布数据摘要")
        print("=" * 60)
        
        if 'city_id' in shap_df.columns:
            print(f"城市数量: {shap_df['city_id'].nunique()}")
        
        if 'year' in shap_df.columns:
            print(f"年份范围: {shap_df['year'].min()} - {shap_df['year'].max()}")
        
        # 主要驱动因子的统计信息
        factors = ['landscan_sum', 'year_trend', 'NTL', 'PRECIP_MEAN']
        available_factors = [f for f in factors if f in shap_df.columns]
        
        print(f"\n主要驱动因子SHAP值统计:")
        for factor in available_factors:
            values = shap_df[factor]
            print(f"  {factor:15s}: 均值={values.mean():.4f}, 标准差={values.std():.4f}, 范围=[{values.min():.4f}, {values.max():.4f}]")
            
    except Exception as e:
        print(f"打印空间摘要时出错: {e}")

def main():
    """主函数"""
    print("开始生成空间分布组合图...")
    
    # 加载SHAP数据
    shap_df = load_shap_data()
    if shap_df is None:
        print("无法加载SHAP数据，退出")
        return
    
    # 加载非洲矢量数据
    africa_gdf = load_africa_shapefile()
    if africa_gdf is None:
        print("无法加载非洲矢量数据，退出")
        return
    
    # 打印数据摘要
    print_spatial_summary(shap_df)
    
    # 创建空间分布图
    output_file = create_spatial_distribution_plot(shap_df, africa_gdf)
    
    if output_file:
        print(f"\n✅ 空间分布组合图生成完成!")
        print(f"📁 输出文件: {output_file}")
    else:
        print("❌ 空间分布组合图生成失败")

if __name__ == "__main__":
    main()