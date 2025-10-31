#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
空间可视化脚本：制作各要素驱动力影响水平的空间分布图

目的：
1. 读取SHAP值CSV文件（cumulative_expansion数据）
2. 以非洲国家矢量作为背景
3. 选择主要驱动因子制作空间分布图
4. 使用适当的颜色映射和图例
5. 保存高质量的图片文件

作者：锐多宝 (ruiduobao)
日期：2025年1月
"""

import pandas as pd
import geopandas as gpd
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import LinearSegmentedColormap
import seaborn as sns
from pathlib import Path
import warnings
warnings.filterwarnings('ignore')

# 设置中文字体
plt.rcParams['font.sans-serif'] = ['SimHei', 'DejaVu Sans']
plt.rcParams['axes.unicode_minus'] = False

class SpatialVisualizer:
    """
    空间可视化类，用于制作SHAP值的空间分布图
    """
    
    def __init__(self, shap_file_path, africa_shapefile_path, output_dir):
        """
        初始化空间可视化器
        
        参数:
        - shap_file_path: SHAP值CSV文件路径
        - africa_shapefile_path: 非洲国家矢量文件路径
        - output_dir: 输出目录
        """
        self.shap_file_path = Path(shap_file_path)
        self.africa_shapefile_path = Path(africa_shapefile_path)
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(exist_ok=True)
        
        # 创建日志文件
        self.log_file = self.output_dir / "spatial_visualization.log"
        
        print(f"初始化空间可视化器...")
        self._log("空间可视化器初始化完成")
    
    def _log(self, message):
        """记录日志信息"""
        with open(self.log_file, 'a', encoding='utf-8') as f:
            f.write(f"{pd.Timestamp.now()}: {message}\n")
        print(message)
    
    def load_data(self):
        """
        加载SHAP值数据和非洲国家矢量数据
        """
        try:
            # 加载SHAP值数据
            self._log("正在加载SHAP值数据...")
            self.shap_data = pd.read_csv(self.shap_file_path)
            self._log(f"SHAP数据加载完成，共{len(self.shap_data)}条记录")
            
            # 加载非洲国家矢量数据
            self._log("正在加载非洲国家矢量数据...")
            self.africa_gdf = gpd.read_file(self.africa_shapefile_path)
            self._log(f"非洲矢量数据加载完成，共{len(self.africa_gdf)}个国家")
            
            # 创建城市点数据的GeoDataFrame
            self._log("正在创建城市点数据...")
            self.cities_gdf = gpd.GeoDataFrame(
                self.shap_data,
                geometry=gpd.points_from_xy(self.shap_data.longitude, self.shap_data.latitude),
                crs='EPSG:4326'
            )
            self._log(f"城市点数据创建完成，共{len(self.cities_gdf)}个城市点")
            
            return True
            
        except Exception as e:
            self._log(f"数据加载失败: {str(e)}")
            return False
    
    def identify_key_factors(self, top_n=8):
        """
        识别主要驱动因子（基于SHAP值的绝对值平均值）
        
        参数:
        - top_n: 选择前N个重要因子
        
        返回:
        - key_factors: 主要驱动因子列表
        """
        # 获取所有SHAP列
        shap_columns = [col for col in self.shap_data.columns if col.startswith('shap_')]
        
        # 计算每个因子的SHAP值绝对值平均值
        factor_importance = {}
        for col in shap_columns:
            factor_name = col.replace('shap_', '')
            importance = abs(self.shap_data[col]).mean()
            factor_importance[factor_name] = importance
        
        # 按重要性排序
        sorted_factors = sorted(factor_importance.items(), key=lambda x: x[1], reverse=True)
        
        # 选择前top_n个因子
        key_factors = [factor[0] for factor in sorted_factors[:top_n]]
        
        self._log(f"识别出的主要驱动因子: {key_factors}")
        
        # 记录因子重要性
        importance_df = pd.DataFrame(sorted_factors, columns=['Factor', 'Importance'])
        importance_df.to_csv(self.output_dir / "factor_importance_ranking.csv", index=False)
        
        return key_factors
    
    def create_spatial_map(self, factor_name, year=None, figsize=(15, 12)):
        """
        创建单个因子的空间分布图
        
        参数:
        - factor_name: 因子名称
        - year: 指定年份（如果为None，则使用所有年份的平均值）
        - figsize: 图片尺寸
        """
        try:
            # 准备数据
            if year is not None:
                data_subset = self.cities_gdf[self.cities_gdf['year'] == year].copy()
                title_suffix = f"({year}年)"
            else:
                # 计算所有年份的平均值
                data_subset = self.cities_gdf.groupby(['city_id', 'longitude', 'latitude']).agg({
                    f'shap_{factor_name}': 'mean'
                }).reset_index()
                data_subset = gpd.GeoDataFrame(
                    data_subset,
                    geometry=gpd.points_from_xy(data_subset.longitude, data_subset.latitude),
                    crs='EPSG:4326'
                )
                title_suffix = "(2000-2021年平均)"
            
            shap_col = f'shap_{factor_name}'
            if shap_col not in data_subset.columns:
                self._log(f"警告：因子 {factor_name} 不存在于数据中")
                return
            
            # 创建图形
            fig, ax = plt.subplots(1, 1, figsize=figsize)
            
            # 绘制非洲国家边界
            self.africa_gdf.plot(ax=ax, color='lightgray', edgecolor='white', linewidth=0.5, alpha=0.7)
            
            # 准备颜色映射
            shap_values = data_subset[shap_col]
            vmin, vmax = shap_values.quantile([0.05, 0.95])  # 使用5%和95%分位数避免极值影响
            
            # 创建自定义颜色映射（负值用蓝色，正值用红色）
            if vmin < 0 and vmax > 0:
                # 双向颜色映射
                colors = ['#2166ac', '#4393c3', '#92c5de', '#d1e5f0', '#f7f7f7', 
                         '#fddbc7', '#f4a582', '#d6604d', '#b2182b']
                n_bins = len(colors)
                cmap = LinearSegmentedColormap.from_list('custom', colors, N=n_bins)
                norm_center = 0
            else:
                # 单向颜色映射
                if vmax <= 0:
                    cmap = plt.cm.Blues_r
                else:
                    cmap = plt.cm.Reds
                norm_center = None
            
            # 绘制城市点
            scatter = data_subset.plot(
                column=shap_col,
                ax=ax,
                cmap=cmap,
                markersize=30,
                alpha=0.8,
                vmin=vmin,
                vmax=vmax,
                legend=True,
                legend_kwds={
                    'label': f'SHAP值 ({factor_name})',
                    'orientation': 'horizontal',
                    'shrink': 0.8,
                    'pad': 0.1
                }
            )
            
            # 设置标题和标签
            factor_name_cn = self._get_factor_chinese_name(factor_name)
            ax.set_title(f'{factor_name_cn}驱动力影响水平空间分布图{title_suffix}', 
                        fontsize=16, fontweight='bold', pad=20)
            ax.set_xlabel('经度', fontsize=12)
            ax.set_ylabel('纬度', fontsize=12)
            
            # 设置地图范围（非洲范围）
            ax.set_xlim(-20, 55)
            ax.set_ylim(-35, 40)
            
            # 添加网格
            ax.grid(True, alpha=0.3)
            
            # 添加统计信息文本
            stats_text = f"样本数: {len(data_subset)}\n" \
                        f"平均值: {shap_values.mean():.3f}\n" \
                        f"标准差: {shap_values.std():.3f}"
            ax.text(0.02, 0.98, stats_text, transform=ax.transAxes, 
                   verticalalignment='top', bbox=dict(boxstyle='round', facecolor='white', alpha=0.8))
            
            # 保存图片
            output_filename = f"spatial_map_{factor_name}{'_' + str(year) if year else '_average'}.png"
            output_path = self.output_dir / output_filename
            plt.savefig(output_path, dpi=300, bbox_inches='tight', facecolor='white')
            plt.close()
            
            self._log(f"空间分布图已保存: {output_path}")
            
        except Exception as e:
            self._log(f"创建空间分布图失败 ({factor_name}): {str(e)}")
    
    def _get_factor_chinese_name(self, factor_name):
        """
        获取因子的中文名称
        """
        name_mapping = {
            'NTL': '夜间灯光',
            'landscan_sum': '人口密度',
            'DEM_MEAN': '平均海拔',
            'SLOPE_MEAN': '平均坡度',
            'TEMP_MEAN': '平均温度',
            'PRECIP_MEAN': '平均降水',
            'ocean_distance_km': '距海距离',
            'RIVER_DISTANCE_KM_MULTIPOINT': '距河距离',
            'is_capital': '是否首都',
            'Total_Pixels': '城市规模',
            'impervious_ratio': '不透水面比例',
            'impervious_area_km2': '不透水面面积',
            'lei_dominant_ratio': 'LEI主导比例',
            'year_trend': '年份趋势',
            'longitude': '经度',
            'latitude': '纬度'
        }
        return name_mapping.get(factor_name, factor_name)
    
    def create_multi_factor_comparison(self, factors, year=None, figsize=(20, 15)):
        """
        创建多因子对比图
        
        参数:
        - factors: 因子列表
        - year: 指定年份
        - figsize: 图片尺寸
        """
        try:
            n_factors = len(factors)
            n_cols = 3
            n_rows = (n_factors + n_cols - 1) // n_cols
            
            fig, axes = plt.subplots(n_rows, n_cols, figsize=figsize)
            if n_rows == 1:
                axes = axes.reshape(1, -1)
            
            # 准备数据
            if year is not None:
                data_subset = self.cities_gdf[self.cities_gdf['year'] == year].copy()
                title_suffix = f"({year}年)"
            else:
                # 计算所有年份的平均值
                agg_dict = {f'shap_{factor}': 'mean' for factor in factors}
                data_subset = self.cities_gdf.groupby(['city_id', 'longitude', 'latitude']).agg(agg_dict).reset_index()
                data_subset = gpd.GeoDataFrame(
                    data_subset,
                    geometry=gpd.points_from_xy(data_subset.longitude, data_subset.latitude),
                    crs='EPSG:4326'
                )
                title_suffix = "(2000-2021年平均)"
            
            for i, factor in enumerate(factors):
                row = i // n_cols
                col = i % n_cols
                ax = axes[row, col]
                
                # 绘制非洲国家边界
                self.africa_gdf.plot(ax=ax, color='lightgray', edgecolor='white', linewidth=0.3, alpha=0.7)
                
                shap_col = f'shap_{factor}'
                if shap_col in data_subset.columns:
                    shap_values = data_subset[shap_col]
                    vmin, vmax = shap_values.quantile([0.05, 0.95])
                    
                    # 创建颜色映射
                    if vmin < 0 and vmax > 0:
                        colors = ['#2166ac', '#92c5de', '#f7f7f7', '#fddbc7', '#b2182b']
                        cmap = LinearSegmentedColormap.from_list('custom', colors, N=len(colors))
                    else:
                        cmap = plt.cm.RdYlBu_r if vmax > 0 else plt.cm.Blues_r
                    
                    # 绘制城市点
                    data_subset.plot(
                        column=shap_col,
                        ax=ax,
                        cmap=cmap,
                        markersize=15,
                        alpha=0.7,
                        vmin=vmin,
                        vmax=vmax
                    )
                
                # 设置子图标题
                factor_name_cn = self._get_factor_chinese_name(factor)
                ax.set_title(f'{factor_name_cn}', fontsize=12, fontweight='bold')
                ax.set_xlim(-20, 55)
                ax.set_ylim(-35, 40)
                ax.set_xticks([])
                ax.set_yticks([])
            
            # 隐藏多余的子图
            for i in range(n_factors, n_rows * n_cols):
                row = i // n_cols
                col = i % n_cols
                axes[row, col].set_visible(False)
            
            # 设置总标题
            fig.suptitle(f'主要驱动因子空间分布对比图{title_suffix}', fontsize=16, fontweight='bold')
            
            # 调整布局
            plt.tight_layout()
            
            # 保存图片
            output_filename = f"multi_factor_comparison{'_' + str(year) if year else '_average'}.png"
            output_path = self.output_dir / output_filename
            plt.savefig(output_path, dpi=300, bbox_inches='tight', facecolor='white')
            plt.close()
            
            self._log(f"多因子对比图已保存: {output_path}")
            
        except Exception as e:
            self._log(f"创建多因子对比图失败: {str(e)}")
    
    def run_visualization(self):
        """
        运行完整的可视化流程
        """
        self._log("开始空间可视化流程...")
        
        # 1. 加载数据
        if not self.load_data():
            self._log("数据加载失败，终止可视化流程")
            return
        
        # 2. 识别主要驱动因子
        key_factors = self.identify_key_factors(top_n=8)
        
        # 3. 为每个主要因子创建空间分布图（平均值）
        self._log("正在创建各因子的空间分布图...")
        for factor in key_factors:
            self.create_spatial_map(factor)
        
        # 4. 创建多因子对比图
        self._log("正在创建多因子对比图...")
        self.create_multi_factor_comparison(key_factors[:6])  # 选择前6个因子进行对比
        
        # 5. 为特定年份创建图表（如2020年）
        self._log("正在创建2020年的空间分布图...")
        if 2020 in self.shap_data['year'].values:
            for factor in key_factors[:4]:  # 选择前4个因子
                self.create_spatial_map(factor, year=2020)
            self.create_multi_factor_comparison(key_factors[:6], year=2020)
        
        self._log("空间可视化流程完成！")

def main():
    """
    主函数
    """
    # 设置文件路径（使用绝对路径）
    base_dir = Path(r"F:\BaiduSyncdisk\论文\非洲城市发展和驱动力分析\代码\基于GISA不透水面分析_2025.07.16\4.驱动力分析")
    shap_file_path = base_dir / "分析结果" / "shap_values_by_city_cumulative_expansion.csv"
    africa_shapefile_path = r"F:\BaiduSyncdisk\论文\非洲城市发展和驱动力分析\数据\区划数据\gadm_410-levels\非洲国家区域矢量.shp"
    output_dir = base_dir / "分析结果" / "spatial_visualization"
    
    # 创建可视化器
    visualizer = SpatialVisualizer(shap_file_path, africa_shapefile_path, output_dir)
    
    # 运行可视化
    visualizer.run_visualization()
    
    print("\n=== 空间可视化完成 ===")
    print(f"输出目录: {output_dir}")
    print("生成的文件包括:")
    print("1. factor_importance_ranking.csv - 因子重要性排名")
    print("2. spatial_map_*.png - 各因子空间分布图")
    print("3. multi_factor_comparison_*.png - 多因子对比图")
    print("4. spatial_visualization.log - 处理日志")

if __name__ == "__main__":
    main()